# Joint fine-tune SOG exports

These files are compact, lossy web-compatible SOG exports, not replacements for the original PLYs. They are in the original scene coordinate system. No splats were intentionally filtered; the conversion reorders them.

| Export | Source PLY | Source SHA-256 | Export SHA-256 | Export bytes |
| --- | --- | --- | --- | ---: |
| `first_p3_fd_joint_sh0.sog` | `/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/new_home_r2/exp/p3_fd/splat/scene.ply` | `9e9be4f43280756de8a7b0d7a4f7da9d17f7050b93892d6af5b82b2f4049327f` | `36bf877a2803d88e1d5e9fdbb4e2e26a4816faad9a4f7a8125660c9d9426c08a` | 28,532,554 |
| `second_controlled_joint_sh0.sog` | `/home/utkarsh/r2-wt/reports/new-home-joint-experiment/second-run/output/splat/scene.ply` | `6b5a218e12b2f23ae11a7006b29b6f1f3626c29ee0e1704264e73da6659af0e1` | `b756f66c6831cf33e45a6d01986ab5b83f46424b7aa79cb2c1b85e96b8468cc0` | 27,408,990 |

Both source and decoded SOG contain 2,634,779 Gaussians; both SOG ZIP integrity checks passed. Each is below 50,000,000 bytes. Decode verification used `splat-transform <file.sog> null` and `unzip -t <file.sog>`; this does not measure visual fidelity.

Created with the existing `@playcanvas/splat-transform` v1.6.0 CLI: `splat-transform -g cpu <source.ply> -H 0 <output.sog>`. `-H 0` removes all higher spherical harmonic bands, leaving only the view-independent color term, so view-dependent appearance is lost. SOG also quantizes/compresses splat attributes; positions, orientations, scales, colors and opacity are not bit-exact. An initial full-SH CPU conversion was stopped after 20 minutes while clustering; the SH0 exports were used instead. The saved p3_fd source matches the existing baseline report, which notes that historical lineage is not independently immutable.
