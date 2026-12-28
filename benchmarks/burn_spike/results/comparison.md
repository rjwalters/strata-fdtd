# load average before: 14.61 17.64 24.52
# 2026-12-27T06:52:27Z threads=2 steps=20 repeat=5 sizes=50,100,200
# Intel(R) Xeon(R) Platinum 8488C | Linux 7.0.0-1018-aws
# software Vulkan (lavapipe): 1

| backend | grid | variant | ms/step | Mcells/s |
|---|---|---|---:|---:|
| ndarray | 50 | mirror | 7.553 | 16.5 |
| ndarray | 50 | minimal | 6.407 | 19.5 |
| ndarray | 50 | padded | 5.229 | 23.9 |
| ndarray | 100 | mirror | 65.363 | 15.3 |
| ndarray | 100 | minimal | 54.111 | 18.5 |
| ndarray | 100 | padded | 44.221 | 22.6 |
| ndarray | 200 | mirror | 715.184 | 11.2 |
| ndarray | 200 | minimal | 609.347 | 13.1 |
| ndarray | 200 | padded | 609.100 | 13.1 |

| backend | grid | variant | ms/step | Mcells/s |
|---|---|---|---:|---:|
| fusion<cubecl<wgpu<spirv>>> | 50 | mirror | 34.995 | 3.6 |
| fusion<cubecl<wgpu<spirv>>> | 50 | minimal | 33.894 | 3.7 |
| fusion<cubecl<wgpu<spirv>>> | 50 | padded | 18.883 | 6.6 |
| fusion<cubecl<wgpu<spirv>>> | 100 | mirror | 71.656 | 14.0 |
| fusion<cubecl<wgpu<spirv>>> | 100 | minimal | 71.084 | 14.1 |
| fusion<cubecl<wgpu<spirv>>> | 100 | padded | 48.156 | 20.8 |
| fusion<cubecl<wgpu<spirv>>> | 200 | mirror | 248.888 | 32.1 |
| fusion<cubecl<wgpu<spirv>>> | 200 | minimal | 186.903 | 42.8 |
| fusion<cubecl<wgpu<spirv>>> | 200 | padded | 234.748 | 34.1 |

| impl | grid | variant | ms/step | Mcells/s |
|---|---|---|---:|---:|
| numpy | 50 | - | 3.342 | 37.4 |
| torch-cpu | 50 | - | 2.862 | 43.7 |
| native | 50 | - | 0.193 | 647.5 |
| numpy | 100 | - | 24.464 | 40.9 |
| torch-cpu | 100 | - | 17.662 | 56.6 |
| native | 100 | - | 1.486 | 673.1 |
| numpy | 200 | - | 151.390 | 52.8 |
| torch-cpu | 200 | - | 157.744 | 50.7 |
| native | 200 | - | 15.630 | 511.8 |

# load average after: 25.49 24.76 25.02

## Merged (best of 5, 2 threads)

| impl | grid | variant | ms/step | Mcells/s |
|---|---|---|---:|---:|
| numpy | 50 | - | 3.342 | 37.4 |
| torch-cpu | 50 | - | 2.862 | 43.7 |
| native | 50 | - | 0.193 | 647.5 |
| burn-ndarray | 50 | minimal | 6.407 | 19.5 |
| burn-ndarray | 50 | mirror | 7.553 | 16.6 |
| burn-ndarray | 50 | padded | 5.229 | 23.9 |
| burn-wgpu (lavapipe) | 50 | minimal | 33.894 | 3.7 |
| burn-wgpu (lavapipe) | 50 | mirror | 34.995 | 3.6 |
| burn-wgpu (lavapipe) | 50 | padded | 18.883 | 6.6 |
| numpy | 100 | - | 24.464 | 40.9 |
| torch-cpu | 100 | - | 17.662 | 56.6 |
| native | 100 | - | 1.486 | 673.1 |
| burn-ndarray | 100 | minimal | 54.111 | 18.5 |
| burn-ndarray | 100 | mirror | 65.363 | 15.3 |
| burn-ndarray | 100 | padded | 44.221 | 22.6 |
| burn-wgpu (lavapipe) | 100 | minimal | 71.084 | 14.1 |
| burn-wgpu (lavapipe) | 100 | mirror | 71.656 | 14.0 |
| burn-wgpu (lavapipe) | 100 | padded | 48.156 | 20.8 |
| numpy | 200 | - | 151.390 | 52.8 |
| torch-cpu | 200 | - | 157.744 | 50.7 |
| native | 200 | - | 15.630 | 511.8 |
| burn-ndarray | 200 | minimal | 609.347 | 13.1 |
| burn-ndarray | 200 | mirror | 715.184 | 11.2 |
| burn-ndarray | 200 | padded | 609.100 | 13.1 |
| burn-wgpu (lavapipe) | 200 | minimal | 186.903 | 42.8 |
| burn-wgpu (lavapipe) | 200 | mirror | 248.888 | 32.1 |
| burn-wgpu (lavapipe) | 200 | padded | 234.748 | 34.1 |
