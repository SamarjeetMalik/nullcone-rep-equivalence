"""Re-run the fast numerical checks and compare them with the shipped results.

Usage (from anywhere):
    python reproduce_fast.py            # all fast checks, roughly 15 minutes in total on a laptop
    python reproduce_fast.py bessel_check width_check    # a subset, by name

The scripts run in a temporary copy of code/ and results/, so the shipped files are never
overwritten. For every check the script prints whether the regenerated output agrees with
the shipped file:
  * text outputs: every printed number is compared; a difference is reported in units of
    the last printed digit;
  * JSON outputs: every number is compared; the largest relative difference is reported.
Leave the BLAS thread count at its default: the Legendre-basis checks (jk_legendre_split,
jk_weights_legendre) are ill-conditioned at large K and change in the fourth digit when the
thread count changes. Slow checks (minutes to hours) are listed in README.md and are not run here.
"""
import json, math, os, re, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.abspath(__file__))

# name: (command relative to the release root, files compared: (generated, shipped))
# 'stdout' means the script's standard output is compared with the shipped text file.
FAST = {
    'logs_identity_check':  ('code/logs_identity_check.py',  [('stdout', 'results/logs_identity_check.txt')]),
    'width_check':          ('code/width_check.py',          [('stdout', 'results/width_check.txt')]),
    'hardy_constant_fem':   ('code/hardy_constant_fem.py',   [('stdout', 'results/hardy_constant_fem.txt')]),
    'bessel_check':         ('code/bessel_check.py',         [('results/bessel_check.json',) * 2]),
    'beta_asymptotics':     ('code/beta_asymptotics.py',     [('stdout', 'results/beta_asymptotics.txt')]),
    'proofcheck':           ('code/proofcheck.py',           [('results/proofcheck.json',) * 2]),
    'corner_check':         ('code/corner_check.py',         [('results/corner_check.json',) * 2]),
    'v3_vs_K_check':        ('code/v3_vs_K_check.py',        [('stdout', 'results/v3_vs_K_check.txt')]),
    'zeromode_check':       ('code/zeromode_check.py',       [('results/zeromode_check.json',) * 2]),
    'reduced_modes_check':  ('code/reduced_modes_check.py',  [('results/reduced_modes_check.json',) * 2]),
    'clock_split_galerkin': ('code/clock_split_galerkin.py', [('results/clock_split_galerkin.json',) * 2]),
    'clock_split_check':    ('code/clock_split_check.py',    [('stdout', 'results/clock_split_check.txt')]),
    'silva_packet_ratio':   ('code/silva_packet_ratio.py',   [('stdout', 'results/silva_packet_ratio.txt')]),
    'soft':                 ('code/soft.py',                 [('stdout', 'results/soft_direction.txt')]),
    'glue':                 ('code/glue.py',                 [('stdout', 'results/glue_corner.txt')]),
    'experiments':          ('code/experiments.py',          [('results/E%d_%s.json' % (i, n),) * 2 for i, n in
                                                              ((1, 'focusing_spectrum'), (2, 'reparametrisation_shale'),
                                                               (3, 'constant_rescaling'), (4, 'displacement'),
                                                               (5, 'renormalised_clock'))]),
    'clock_form_fem':       ('code/clock_form_fem.py',       [('results/clock_form_fem_eps0.1_h0.02.json',) * 2]),
    'clock_form_normcheck': ('code/clock_form_normcheck.py', [('stdout', 'results/clock_form_normcheck.txt')]),
}
FAST.update({
    'clock_spectral_controls':     ('code/clock_spectral_controls.py',     [('stdout', 'results/clock_spectral_controls.txt'),
                                                                            ('results/clock_spectral_controls.json',) * 2]),
    'clock_squeezed_min_controls': ('code/clock_squeezed_min_controls.py', [('stdout', 'results/clock_squeezed_min_controls.txt')]),
    'converse_kink':               ('code/converse_kink.py',               [('stdout', 'results/converse_kink.txt')]),
    'form_correspondence_check':   ('code/form_correspondence_check.py',   [('stdout', 'results/form_correspondence_check.txt')]),
    'jk_fourier_kernel':           ('code/jk_fourier_kernel.py',           [('stdout', 'results/jk_fourier_kernel.txt')]),
    'jk_legendre_split':           ('code/jk_legendre_split.py',           [('stdout', 'results/jk_legendre_split.txt')]),
    'jk_weights_fourier':          ('code/jk_weights_fourier.py',          [('stdout', 'results/jk_weights_fourier.txt')]),
    'jk_weights_legendre':         ('code/jk_weights_legendre.py',         [('stdout', 'results/jk_weights_legendre.txt')]),
    'jk_lambda_even_shapes':       ('code/jk_lambda_even_shapes.py',       [('stdout', 'results/jk_lambda_even_shapes.txt')]),
    'jk_lambda_even_extremes':     ('code/jk_lambda_even_extremes.py',     [('stdout', 'results/jk_lambda_even_extremes.txt')]),
    'jk_bspline_shapes':           ('code/jk_bspline_shapes.py',           [('stdout', 'results/jk_bspline_shapes.txt')]),
    'jk_shapes_analyse':           ('code/jk_shapes_analyse.py',           [('stdout', 'results/jk_shapes_analysis.txt')]),
    'jk_shapes_shift':             ('code/jk_shapes_shift.py',             [('stdout', 'results/jk_shapes_shift.txt')]),
    'blind_coef':                  ('code/blind_ThmC/coef.py',             [('stdout', 'results/blind_ThmC/coef.txt')]),
    'blind_galerkin':              ('code/blind_ThmC/galerkin.py',         [('stdout', 'results/blind_ThmC/galerkin.txt')]),
    'blind_modes':                 ('code/blind_ThmC/modes.py',            [('stdout', 'results/blind_ThmC/modes.txt')]),
    'blind_supbound':              ('code/blind_ThmC/supbound.py',         [('stdout', 'results/blind_ThmC/supbound.txt')]),
    'independent_controls':        ('code/independent_checks/controls.py', [('stdout', 'results/independent_checks/controls.txt')]),
})

NUM = re.compile(r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?')


def _unit(tok):
    mant, _, exp = tok.lower().partition('e')
    dec = len(mant.split('.')[1]) if '.' in mant else 0
    return 10.0 ** ((int(exp) if exp else 0) - dec)


# Round-off residuals printed as diagnostics (e.g. |J^2+1|max=1.5e-13, inv 4e-14, cross/|G|=8e-15)
# change with the BLAS thread count; they are dropped before comparing.
RESID = re.compile(r'(\|J\^2\+1\|max=|\(inv |cross/\|G\|=)\s*[-+0-9.eE]+')


def _strip_comments(t):
    # lines starting with '#' are annotations added to a results file after the run
    t = '\n'.join(l for l in t.splitlines() if not l.lstrip().startswith('#'))
    return RESID.sub(r'\1', t)


def compare_text(new, old):
    a, b = NUM.findall(_strip_comments(new)), NUM.findall(_strip_comments(old))
    if len(a) != len(b):
        return False, 'different number of printed values (%d vs %d)' % (len(a), len(b))
    worst, ndiff = 0.0, 0
    for x, y in zip(a, b):
        if x == y:
            continue
        ndiff += 1
        worst = max(worst, abs(float(x) - float(y)) / max(_unit(x), _unit(y)))
    if ndiff == 0:
        return True, 'identical'
    return worst <= 1.0, '%d of %d values differ, by at most %.2g in the last printed digit' % (ndiff, len(a), worst)


def _flat(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _flat(v, p + '/' + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _flat(v, p + '[%d]' % i)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield p, float(o)


# Entries dominated by round-off, not used in either paper (see README, "Verification"):
# the energy differences of clock_form_fem at the three largest walls, and the residual frame_err of E5.
IGNORE = re.compile(r'^/runs\[[456]\]/dE_[Ks]$|/frame_err\[\d+\]$')


def compare_json(new, old, rtol=1e-6, atol=1e-12):
    a, b = dict(_flat(json.loads(new))), dict(_flat(json.loads(old)))
    a = {k: v for k, v in a.items() if not IGNORE.search(k)}
    b = {k: v for k, v in b.items() if not IGNORE.search(k)}
    if set(a) != set(b):
        return False, 'different JSON structure'
    worst = 0.0
    for k in a:
        x, y = a[k], b[k]
        if x == y or (math.isnan(x) and math.isnan(y)) or abs(x - y) <= atol:
            continue
        worst = max(worst, abs(x - y) / max(abs(x), abs(y)))
    return worst <= rtol, ('identical' if worst == 0 else 'max relative difference %.2g' % worst)


def main(names):
    py = sys.executable
    work = tempfile.mkdtemp(prefix='nullcone_repro_')
    for d in ('code', 'results', 'figures'):
        shutil.copytree(os.path.join(ROOT, d), os.path.join(work, d))
    print('working copy:', work)
    ok_all = True
    for name in names:
        cmd, checks = FAST[name]
        t = time.time()
        p = subprocess.run([py] + cmd.split(), cwd=work, capture_output=True, text=True)
        dt = time.time() - t
        if p.returncode != 0:
            ok_all = False
            print('%-24s FAILED (exit %d) after %.0f s\n%s' % (name, p.returncode, dt, p.stderr[-2000:]))
            continue
        for gen, shipped in checks:
            new = p.stdout if gen == 'stdout' else open(os.path.join(work, gen)).read()
            old = open(os.path.join(ROOT, shipped)).read()
            ok, msg = (compare_json if shipped.endswith('.json') else compare_text)(new, old)
            ok_all &= ok
            print('%-24s %5.0f s  %-4s %s: %s' % (name, dt, 'OK' if ok else 'DIFF', shipped, msg), flush=True)
    shutil.rmtree(work, ignore_errors=True)
    print('\nall checks agree with the shipped results' if ok_all else '\nsome checks differ; see above')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sel = sys.argv[1:] or list(FAST)
    unknown = [s for s in sel if s not in FAST]
    if unknown:
        sys.exit('unknown check(s): %s; available: %s' % (unknown, ', '.join(FAST)))
    sys.exit(main(sel))
