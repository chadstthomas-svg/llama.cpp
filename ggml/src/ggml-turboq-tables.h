#pragma once

#if defined(__METAL_VERSION__)
#define GGML_TURBOQ_TABLE static constant
#else
#define GGML_TURBOQ_TABLE static const
#endif

// Shared Lloyd-Max codebooks and rotation signs for TurboQuant.

GGML_TURBOQ_TABLE float turboq_codebook_2bit[4] = {
    -1.5104f, -0.4528f, 0.4528f, 1.5104f,
};

GGML_TURBOQ_TABLE float turboq_codebook_3bit[8] = {
    -2.1520f, -1.3440f, -0.7560f, -0.2451f,
     0.2451f,  0.7560f,  1.3440f,  2.1520f,
};

GGML_TURBOQ_TABLE float turboq_codebook_4bit[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f,
};

GGML_TURBOQ_TABLE float turboq_boundaries_2bit[3] = {
    -0.9816f, 0.0000f, 0.9816f,
};

GGML_TURBOQ_TABLE float turboq_boundaries_3bit[7] = {
    -1.7480f, -1.0500f, -0.5006f, 0.0000f,
     0.5006f,  1.0500f,  1.7480f,
};

GGML_TURBOQ_TABLE float turboq_boundaries_4bit[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.0993f,
    -0.7996f, -0.5225f, -0.2583f,  0.0000f,
     0.2583f,  0.5225f,  0.7996f,  1.0993f,
     1.4371f,  1.8435f,  2.4008f,
};

// FWHT sign arrays (seed=42) for 128-element rotation - used by TBQ4_0.
// Same arrays as dflash's turbo-wht.cu, matching CUDA __constant__ arrays.
GGML_TURBOQ_TABLE float turboq_wht_signs1[128] = {
    -1, 1, 1,-1,-1, 1,-1, 1,-1,-1, 1, 1, 1, 1, 1, 1, 1,-1, 1,-1, 1,-1,-1, 1, 1, 1,-1, 1, 1,-1,-1,-1,
    -1, 1, 1,-1, 1, 1,-1, 1,-1, 1, 1,-1,-1, 1,-1, 1, 1, 1, 1,-1,-1,-1,-1,-1, 1,-1, 1, 1, 1, 1,-1, 1,
    -1,-1, 1,-1,-1,-1, 1,-1,-1,-1, 1,-1,-1,-1, 1, 1, 1,-1,-1, 1, 1, 1,-1,-1, 1, 1,-1, 1, 1,-1, 1,-1,
    -1, 1, 1,-1, 1,-1, 1,-1, 1, 1, 1, 1,-1, 1,-1, 1, 1,-1, 1, 1,-1,-1,-1,-1,-1, 1, 1,-1, 1, 1,-1, 1};
GGML_TURBOQ_TABLE float turboq_wht_signs2[128] = {
     1, 1, 1, 1,-1, 1, 1,-1, 1,-1,-1,-1, 1,-1,-1,-1, 1, 1,-1,-1, 1,-1, 1,-1, 1,-1,-1, 1,-1, 1, 1, 1,
     1, 1,-1,-1,-1, 1,-1,-1,-1,-1,-1,-1, 1, 1, 1,-1, 1,-1, 1, 1, 1,-1,-1, 1,-1,-1,-1,-1,-1,-1, 1, 1,
     1,-1, 1,-1,-1,-1,-1, 1,-1, 1,-1, 1,-1,-1, 1, 1,-1, 1,-1, 1, 1,-1, 1,-1,-1,-1,-1, 1,-1,-1, 1,-1,
     1,-1, 1, 1, 1,-1,-1, 1,-1, 1,-1, 1, 1,-1,-1, 1,-1, 1,-1, 1, 1,-1, 1,-1, 1,-1,-1,-1,-1,-1, 1,-1};

// FWHT sign arrays (seed=42) for 128-element rotation - TBQ3_0 specific.
// These differ from the TBQ4 arrays above; CUDA uses identical values in tbq3-cuda.cuh.
GGML_TURBOQ_TABLE float turboq_wht_signs1_tbq3[128] = {
    -1, 1, 1, 1,-1, 1,-1, 1,-1,-1, 1, 1, 1, 1,-1,-1,
     1,-1,-1, 1, 1,-1,-1, 1,-1,-1, 1, 1, 1,-1, 1,-1,
     1,-1, 1, 1,-1,-1, 1, 1,-1, 1,-1,-1, 1, 1,-1, 1,
     1, 1, 1,-1, 1,-1,-1, 1,-1, 1, 1, 1,-1,-1, 1,-1,
    -1, 1,-1,-1, 1,-1, 1, 1,-1, 1,-1, 1, 1,-1,-1, 1,
     1,-1,-1,-1, 1, 1,-1,-1,-1,-1,-1,-1, 1, 1,-1, 1,
    -1,-1, 1, 1,-1, 1, 1, 1,-1,-1,-1, 1, 1,-1, 1,-1,
    -1, 1,-1, 1,-1,-1,-1,-1, 1, 1, 1,-1, 1, 1, 1,-1};
GGML_TURBOQ_TABLE float turboq_wht_signs2_tbq3[128] = {
     1, 1, 1,-1,-1,-1,-1,-1,-1, 1,-1, 1, 1, 1,-1,-1,
     1,-1,-1, 1, 1,-1, 1,-1,-1, 1, 1,-1,-1, 1,-1,-1,
     1, 1, 1,-1,-1,-1, 1,-1,-1, 1,-1,-1,-1,-1,-1,-1,
    -1, 1, 1, 1, 1, 1, 1,-1, 1,-1,-1,-1, 1,-1, 1, 1,
    -1, 1, 1, 1,-1,-1,-1,-1, 1,-1, 1,-1, 1, 1, 1,-1,
     1,-1,-1,-1,-1, 1, 1,-1, 1,-1, 1, 1,-1,-1, 1,-1,
    -1,-1, 1, 1, 1, 1, 1, 1, 1, 1,-1,-1,-1,-1,-1,-1,
     1,-1,-1, 1, 1, 1,-1,-1, 1,-1, 1, 1,-1,-1,-1,-1};

// Lloyd-Max centroids for N(0, 1/sqrt(128)) - native TBQ4 FWHT domain
GGML_TURBOQ_TABLE float turboq_fwht_centroids_4bit[16] = {
    -0.241556f, -0.182907f, -0.143047f, -0.111065f,
    -0.083317f, -0.058069f, -0.034311f, -0.011353f,
     0.011353f,  0.034311f,  0.058069f,  0.083317f,
     0.111065f,  0.143047f,  0.182907f,  0.241556f,
};
GGML_TURBOQ_TABLE float turboq_fwht_midpoints_4bit[15] = {
    -0.212232f, -0.162977f, -0.127056f, -0.097191f, -0.070693f,
    -0.046190f, -0.022832f,  0.000000f,  0.022832f,  0.046190f,
     0.070693f,  0.097191f,  0.127056f,  0.162977f,  0.212232f,
};

// TBQ3_0/TBQ2_0/TBQ1_0 codebooks: Lloyd-Max for N(0, 1), the distribution of a coordinate of a unit vector after
// the unnormalized 128-point FWHT. (The fork's 3-bit table was fitted to a narrower distribution: 37% more error.)
GGML_TURBOQ_TABLE float turboq_fwht_centroids_3bit[8] = {
    -2.151946f, -1.343909f, -0.756005f, -0.245094f,
     0.245094f,  0.756005f,  1.343909f,  2.151946f,
};
GGML_TURBOQ_TABLE float turboq_fwht_midpoints_3bit[7] = {
    -1.747927f, -1.049957f, -0.500550f, 0.0f,
     0.500550f,  1.049957f,  1.747927f,
};
GGML_TURBOQ_TABLE float turboq_fwht_centroids_2bit[4] = { -1.510418f, -0.452780f, 0.452780f, 1.510418f };
GGML_TURBOQ_TABLE float turboq_fwht_midpoints_2bit[3] = { -0.981599f, 0.0f, 0.981599f };
GGML_TURBOQ_TABLE float turboq_fwht_centroids_1bit[2] = { -0.797885f, 0.797885f };

#undef GGML_TURBOQ_TABLE
