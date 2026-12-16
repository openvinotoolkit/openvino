// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/sparse_attention.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <sstream>
#include <string>

#include "base_reference_test.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/sparse_attention_indexer.hpp"

using namespace reference_tests;
using namespace ov;

namespace {

// Inputs are 4-digit decimals. The expected values were computed outside OpenVINO in float64 (NumPy): attention as
// dense softmax over an explicit per-query mask of the selected logical key positions, the indexer by scoring every
// visible block and sorting by (-score, block). For f16 and bf16 the inputs were rounded to the type first.

// SparseAttention case A: R=4 qbs=2 causal=True
const std::vector<float> a_q{
    -1.3366, -0.6743, 0.9183,  0.1007,  1.0625,  -0.7126, -0.6760, 1.6167,  0.7511,  0.4794,  -1.2421, -0.0670, -0.0840,
    1.4348,  1.8624,  -0.3501, -0.0098, 0.3815,  -0.1194, -1.1692, -1.0098, 0.4443,  1.2976,  0.3100,  0.2298,  -1.1262,
    0.5677,  -0.2416, 1.3940,  -0.7014, -1.2181, 0.0077,  -0.1086, -0.9311, -1.7194, 0.9627,  0.3262,  -2.3438, 0.3358,
    -1.2747, 0.5037,  0.2783,  0.2002,  -0.4959, -1.2349, 0.5233,  1.0995,  0.4193,  0.7171,  1.6293,  1.1024,  -0.4460,
    -0.8861, 0.6903,  0.1460,  -0.9940, 1.2393,  0.5635,  -1.0508, 0.6930,  -0.3585, 0.3025,  -0.3606, 1.7666,  -0.3065,
    0.9186,  -0.0895, 0.1859,  0.2037,  -0.9075, 0.5200,  -1.1969, -0.6286, -0.2212, -1.0297, 1.5138,  0.0149,  -0.5289,
    0.6021,  0.5541,  -2.7630, 1.2120,  -0.0672, -0.0648, -0.1372, 0.8992,  -1.0075, -0.8696, -0.3419, 0.8227,  0.1793,
    -0.2989, 0.9308,  -0.9124, -0.8088, 0.4169,  1.9624,  0.7751,  0.5508,  -1.1642, -1.1942, -1.2896, -1.3548, -1.2257,
    0.1174,  -0.8992, 2.5717,  -0.3444, -2.3632, -0.3151, 0.2947,  -0.2407, 0.9314,  -0.9827, -1.6410, -0.6118, 1.1448,
    -1.2270, 0.6281,  -0.7792, 0.9389,  0.6734,  -1.4061, 0.2279,  1.1647,  -0.0824, 0.5229,  1.6347,  -0.7763, -0.8407,
    -1.9929, 0.1845,  -0.3246, -0.2487, 0.0996,  -0.4099, 0.6997,  -0.9278, -2.7403, 0.0132,  0.3660,  -0.4696, 0.3089,
    0.0802,  1.1331,  -0.8298, 1.3759,  0.0638,  1.0773,  1.8369,  -0.7682, -0.0805, -0.1842, -1.0542, -0.3529, -1.2711,
    -1.2734, 2.2656,  1.0911,  1.1801};
const std::vector<float> a_k{
    0.8890,  1.4225,  1.1283,  0.7762,  1.2104,  1.0250,  0.4329,  -0.3475, -1.2663, -0.2442, -1.0566, 1.8297,
    1.5225,  0.3725,  1.2852,  0.2395,  -1.2193, -1.3547, 1.9874,  -0.7196, 1.3213,  -0.2550, 1.6672,  0.4142,
    0.5793,  0.1398,  0.0315,  0.5085,  -1.1691, -0.0179, -1.0204, -0.2156, 0.3245,  -0.5386, -1.0856, 0.5322,
    -1.4461, -1.0060, -0.0396, -1.1622, -0.8824, 1.0066,  -1.1707, -0.1752, 0.3446,  -0.8165, -0.2384, -0.8741,
    -1.2286, -0.6265, 1.0669,  1.2305,  -2.3212, -0.1247, -0.2503, -0.0974, -1.5166, 0.1980,  -0.0387, 1.0726,
    0.8963,  1.6167,  1.1710,  1.3809,  -0.0647, -1.3964, 0.2613,  -0.3321, -1.1399, 0.6736,  -0.5035, 0.1151,
    -0.3929, 0.0234,  0.0189,  -0.0115, -0.2097, 0.3977,  -0.3763, -0.6011, -0.3639, -0.4358, -0.3569, 1.7326,
    -1.5109, -0.2695, 0.3021,  0.3653,  0.8723,  -1.4114, 1.2324,  0.4885,  -0.0374, 0.7381,  -0.7065, -2.1739,
    -1.3859, 0.1184,  -1.1120, -0.0301, 1.1103,  -1.8468, 0.5767,  -0.5810, 2.0501,  1.2572,  -0.4661, -0.0145,
    1.2541,  0.7300,  -0.1087, 1.7486,  0.9811,  -1.2118, 0.2465,  0.5015,  -1.5996, -0.1991, 2.3219,  0.0963,
    0.8984,  0.2289,  -0.1967, -0.3081, 0.2795,  0.8420,  0.7712,  0.1835,  0.3073,  0.1952,  1.3266,  1.4813,
    0.5785,  -1.3042, -0.1102, -1.2355, 0.9559,  -0.8929, -1.4008, 3.1148,  -0.9063, 2.4198,  1.4837,  0.7009,
    -2.3204, 1.1238,  -0.3054, -1.3083, -2.2937, -1.2180, -0.9945, 0.0043,  -0.4828, -1.3788, 1.4538,  0.9028,
    0.0956,  1.6757,  -0.1691, -0.0991, -0.9611, 1.1560,  1.3239,  1.3739,  0.8659,  -0.7541, -0.6838, 1.8302,
    0.2385,  1.4745,  0.2472,  0.4115,  -0.1077, -1.2918, -0.0878, 0.1630,  -1.8676, 0.0134,  0.6831,  -1.6840,
    0.0542,  1.5388,  -0.0531, 0.6485,  -0.8574, 0.9999,  0.3052,  -0.6510, -0.1156, -0.5141, 0.4877,  1.6224,
    -1.1727, 0.6616,  -0.2627, -1.0999, 1.3889,  0.3556,  1.3850,  0.2548,  -3.3427, 1.7006,  -0.5439, -1.4507,
    -0.8855, -0.4653, 0.8900,  -0.8181};
const std::vector<float> a_v{
    1.7133,  0.6023,  -0.6076, -1.6611, 0.8557,  0.4260,  -0.3111, -1.1575, 0.2638,  0.1945,  -0.7982, -0.1884,
    0.4670,  -0.3223, 1.0755,  -2.4844, -0.3077, -0.8207, 2.7276,  0.3931,  0.0428,  0.4311,  0.1466,  -0.5021,
    -1.1095, -0.6730, 0.6167,  -1.7507, -0.0577, -1.0738, 0.8368,  1.7762,  1.4027,  -0.2504, 1.2487,  -0.0720,
    0.7374,  -2.0582, -0.1459, 0.4713,  -2.1553, -0.1991, 2.2150,  1.5219,  0.9980,  0.6410,  0.2155,  0.2921,
    1.1510,  0.4024,  0.7491,  -0.1729, 0.3238,  0.4103,  -0.7096, 0.0053,  -0.4954, 1.2244,  -0.2495, -0.2785,
    -0.2015, 0.3696,  0.2159,  -1.7583, 0.3806,  -0.4098, 0.9462,  1.2852,  0.6239,  -1.9679, 0.6732,  -0.0659,
    -1.6733, -0.9355, 0.7964,  -1.6150, 0.1462,  0.9647,  -1.2933, -1.6215, -0.8768, -0.6830, -0.7108, -1.0483,
    0.1676,  -1.9486, -1.8960, 0.1390,  0.9849,  -1.1728, -0.2540, 0.3094,  -0.1293, 0.7028,  0.7491,  -1.9049,
    -0.1746, 0.8497,  0.3574,  1.0154,  -0.3796, -2.8015, 0.6881,  -0.3047, 0.6550,  1.1565,  0.9110,  0.1523,
    0.4978,  0.4276,  0.4301,  -1.4278, 1.1624,  0.9386,  -0.6145, -0.3723, 1.3616,  0.8346,  -0.4269, 1.7851,
    -0.9175, -0.5760, -0.5824, 0.7068,  -1.0275, -1.7797, 0.3386,  -2.1021, -0.2811, -1.0406, -2.0162, 0.5071,
    0.4905,  1.0834,  0.6379,  -2.0242, -0.4993, 0.5574,  0.1668,  1.0349,  0.9319,  0.5203,  1.2181,  0.4206,
    0.5889,  -0.0823, -0.9198, -0.5390, 0.0715,  -1.9096, 1.6066,  -1.0299, -0.8804, -1.2307, -0.2154, -0.4792};
const std::vector<int64_t> a_ids{0, 2, 1, 1, 0, 0, 2, 2, 0, 1, 2, 0, 0, 0, 0, 0, 1, 2,
                                 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};
const std::vector<int64_t> a_counts{3, 1, 2, 2, 0, 3, 2, 1, 0, 1, 2, 2};
const std::vector<int64_t> a_key_length{13, 9};
const std::vector<float> a_expected_f32{
    0.2119308,  -0.3083090, 0.5342178,  -0.1855086, -0.3775269, 0.0337747,  0.1668862,  0.3384703,  0.3320474,
    -0.5540426, -0.1970639, 0.0110499,  -0.4445574, 0.5248201,  0.0945231,  0.1862894,  -0.1556479, 0.1916277,
    -0.3583294, -0.2115214, 0.0362778,  -0.2269071, -0.0434714, 0.1793061,  0.8569582,  0.1513353,  -0.2723447,
    -0.8876823, 0.2584722,  -0.4175613, -0.1532307, 0.1029371,  -0.1490774, -0.5247382, 0.3396328,  -0.0567838,
    -1.2493879, 0.7715026,  0.0426957,  0.0000000,  0.0000000,  0.0000000,  -0.0211092, 0.2385490,  0.2846699,
    -0.4086169, 0.2819666,  0.0345571,  -0.2085502, 0.2510944,  -0.0205155, -0.7276645, 0.8786478,  0.1633600,
    0.0000000,  0.0000000,  0.0000000,  0.0570374,  0.3195429,  0.3641001,  0.3591339,  0.5557773,  -0.9706671,
    0.5571562,  0.3799747,  -0.8376132, 0.8436638,  0.6368251,  0.2998419,  0.4834215,  -0.1279149, 0.6709593,
    -0.6145000, -0.3723000, 1.3616000,  0.7794604,  -0.1978953, -2.0743942, 0.4442841,  0.5565393,  -0.6907717,
    0.5882813,  0.4833512,  0.3956677,  0.0528782,  0.1981578,  0.7161293,  -0.6145000, -0.3723000, 1.3616000,
    0.5203000,  1.2181000,  0.4206000,  0.5232990,  1.1612497,  0.3620011,  -0.2215358, -0.2519083, 0.2051750,
    0.2307337,  -0.0289095, -0.0695748, 0.3675043,  0.1747773,  -0.5517051, 0.5203000,  1.2181000,  0.4206000,
    0.5309882,  1.0154909,  0.2117588,  -0.8861711, -0.0306713, -0.0069750, 0.2506128,  -0.0722290, 0.0262170,
    1.1836288,  -0.6660396, -0.8231344};
const std::vector<float> a_expected_f16{
    0.2120755,  -0.3082943, 0.5342674,  -0.1854162, -0.3775010, 0.0337543,  0.1670553,  0.3386268,  0.3320210,
    -0.5536950, -0.1970180, 0.0110214,  -0.4445230, 0.5249233,  0.0944067,  0.1862663,  -0.1556083, 0.1916659,
    -0.3582605, -0.2114924, 0.0361188,  -0.2267348, -0.0433347, 0.1792192,  0.8572021,  0.1513500,  -0.2723581,
    -0.8877294, 0.2584765,  -0.4176805, -0.1530449, 0.1029258,  -0.1490718, -0.5245531, 0.3396104,  -0.0567886,
    -1.2488898, 0.7716571,  0.0427838,  0.0000000,  0.0000000,  0.0000000,  -0.0210785, 0.2384306,  0.2846623,
    -0.4085032, 0.2819627,  0.0345706,  -0.2083529, 0.2511042,  -0.0204787, -0.7276266, 0.8786669,  0.1633578,
    0.0000000,  0.0000000,  0.0000000,  0.0571479,  0.3194235,  0.3641011,  0.3590690,  0.5557552,  -0.9707430,
    0.5571360,  0.3800695,  -0.8373538, 0.8435518,  0.6368622,  0.2998773,  0.4832578,  -0.1278895, 0.6707742,
    -0.6142578, -0.3723145, 1.3613281,  0.7796973,  -0.1979735, -2.0741970, 0.4443376,  0.5563991,  -0.6909467,
    0.5882375,  0.4832683,  0.3957400,  0.0526597,  0.1981888,  0.7159898,  -0.6142578, -0.3723145, 1.3613281,
    0.5205078,  1.2177734,  0.4206543,  0.5234966,  1.1609327,  0.3620417,  -0.2216060, -0.2519634, 0.2052097,
    0.2307679,  -0.0290237, -0.0695460, 0.3676787,  0.1745068,  -0.5517764, 0.5205078,  1.2177734,  0.4206543,
    0.5311596,  1.0152000,  0.2117659,  -0.8859365, -0.0306286, -0.0067100, 0.2505313,  -0.0724576, 0.0262457,
    1.1832380,  -0.6661722, -0.8231155};
const std::vector<float> a_expected_bf16{
    0.2105676,  -0.3078626, 0.5339764,  -0.1861592, -0.3756327, 0.0330537,  0.1646547,  0.3378246,  0.3318617,
    -0.5529139, -0.1968838, 0.0116539,  -0.4451409, 0.5248805,  0.0961316,  0.1840735,  -0.1556368, 0.1923346,
    -0.3582546, -0.2113668, 0.0374854,  -0.2276095, -0.0419771, 0.1805614,  0.8537248,  0.1509014,  -0.2704239,
    -0.8835229, 0.2608451,  -0.4121666, -0.1557057, 0.1029779,  -0.1490303, -0.5231947, 0.3385735,  -0.0560846,
    -1.2441077, 0.7707413,  0.0445888,  0.0000000,  0.0000000,  0.0000000,  -0.0221192, 0.2372439,  0.2846445,
    -0.4090883, 0.2816216,  0.0344093,  -0.2089592, 0.2508524,  -0.0203848, -0.7305102, 0.8756343,  0.1633388,
    0.0000000,  0.0000000,  0.0000000,  0.0569059,  0.3178337,  0.3635932,  0.3598024,  0.5555201,  -0.9709601,
    0.5575010,  0.3800730,  -0.8382017, 0.8419113,  0.6345966,  0.3002367,  0.4810819,  -0.1266318, 0.6721479,
    -0.6132812, -0.3710938, 1.3593750,  0.7777711,  -0.1960597, -2.0632898, 0.4450559,  0.5573256,  -0.6890342,
    0.5879016,  0.4822999,  0.3949394,  0.0514281,  0.1980351,  0.7169223,  -0.6132812, -0.3710938, 1.3593750,
    0.5195312,  1.2187500,  0.4199219,  0.5224516,  1.1615456,  0.3610856,  -0.2227807, -0.2517024, 0.2051763,
    0.2302277,  -0.0306304, -0.0694629, 0.3639955,  0.1763300,  -0.5505922, 0.5195312,  1.2187500,  0.4199219,
    0.5298998,  1.0156485,  0.2110262,  -0.8860513, -0.0300597, -0.0104884, 0.2505817,  -0.0731698, 0.0259394,
    1.1775110,  -0.6601525, -0.8203136};
// SparseAttention case B: R=3 qbs=1 causal=False
const std::vector<float> b_q{
    0.1550,  -1.8108, -0.5067, 1.6772,  1.0743,  1.2525,  -0.2752, 1.5878,  2.7896,  0.2349,  -1.3166, -0.4837,
    -0.4431, -0.3785, -0.1070, -1.7599, -1.0813, -1.2084, 2.6399,  -0.0811, -0.0118, -0.9910, 0.0549,  -0.5872,
    0.0319,  0.2414,  0.0234,  2.0011,  -0.0562, -1.0887, -0.6314, -0.5235, -0.6677, 1.3522,  -0.6578, 1.8553,
    -0.6185, -0.7148, 0.1010,  -0.6819, -1.6691, 0.6896,  1.7789,  0.6875,  1.9133,  1.2941,  -0.0250, 0.0702,
    0.5850,  -2.1292, -2.0671, -0.3980, 0.8634,  -0.2897, -1.4532, -0.1393, 1.2665,  -1.9472, 0.6752,  -0.3529,
    -1.1703, -0.1086, -0.5034, 1.5599,  -1.3907, 2.0348,  -0.5409, 1.4751,  0.9461,  0.8784,  0.6037,  -1.2718,
    0.0143,  1.0125,  0.2551,  1.8378,  0.0800,  -0.6871, 0.0494,  0.2972,  0.5212,  0.1393,  0.7953,  -0.2991,
    -0.1928, -1.1438, -0.8787, 0.0996,  -0.0164, 1.2287,  -0.7951, -0.9947, 1.8312,  -0.1419, -0.3582, -0.3793};
const std::vector<float> b_k{-1.5990, -0.2596, -1.2766, 0.2800,  1.3254,  -1.1843, -0.6321, -2.4157, 0.1777, -0.2208,
                             -0.0664, 0.9434,  0.3416,  -0.4679, 0.0088,  0.3266,  0.4591,  1.7081,  1.6529, 0.1829,
                             1.8186,  0.1013,  0.7427,  0.5337,  -0.2002, -0.0729, -0.1946, 1.3006,  0.5052, -0.5732,
                             0.4861,  -0.2360, -0.0657, 0.1206,  0.8483,  1.0501,  0.1254,  0.0106,  1.3324, -0.1164};
const std::vector<float> b_v{-1.6506, 0.1216,  -0.9249, 0.1982, -0.0933, 0.8805,  -1.2058, -0.8549, -0.4163, -0.0230,
                             -1.9995, -0.7424, 0.7471,  1.0420, 1.7861,  -0.0121, -1.0612, 0.4406,  1.2853,  1.8213,
                             1.8709,  -0.8717, -1.3367, 0.0425, 1.2766,  0.0722,  -0.3290, -1.1455, -0.7394, -0.4893};
const std::vector<int64_t> b_ids{0, 1, 1, 3, 3, 3, 2, 3, 3, 0, 0, 1, 1, 1, 3, 1, 7, 1, 2, 3, 3, 0, 1, 2,
                                 1, 3, 0, 0, 2, 0, 0, 1, 0, 3, 2, 2, 3, 2, 2, 3, 2, 1, 0, 1, 0, 3, 0, 3};
const std::vector<int64_t> b_counts{2, 1, 0, 2, 0, 0, 1, 1, 2, 2, 0, 2, 0, 1, 1, 1, 1, 1, 2, 2, 0, 0, 2, 2};
const std::vector<int64_t> b_key_length{10};
const std::vector<float> b_expected_f32{
    -0.6592741, -0.8079370, -0.2774786, 0.2840602,  -0.4004296, 0.7608553,  0.0000000,  0.0000000,  0.0000000,
    -0.3061212, -0.4576703, 0.0789435,  0.0000000,  0.0000000,  0.0000000,  0.0000000,  0.0000000,  0.0000000,
    0.2348872,  -0.6468284, 0.5325244,  -1.1454999, -0.7394000, -0.4893000, 0.3501460,  -0.3070074, 0.7630898,
    -0.0547298, -0.2228532, 0.1902360,  0.0000000,  0.0000000,  0.0000000,  0.3423555,  -0.2437346, 0.7132300,
    0.0000000,  0.0000000,  0.0000000,  -0.5434793, -0.2035331, 0.1720017,  0.0683257,  -0.3805969, 0.3087791,
    -1.4363005, -0.2170324, -0.6904459, -1.4837143, -0.1870418, -0.7387118, 0.1989740,  -0.2989773, 0.2810569,
    0.6391381,  0.4115609,  0.4810081,  0.1665630,  -0.0206980, 0.3086436,  0.0000000,  0.0000000,  0.0000000,
    0.0000000,  0.0000000,  0.0000000,  -0.7569674, -0.2586575, -0.0504701, -0.3377961, -0.2965307, 0.3604817};
const std::vector<float> b_expected_f16{
    -0.6593095, -0.8079625, -0.2774480, 0.2841034,  -0.4002863, 0.7611005,  0.0000000,  0.0000000,  0.0000000,
    -0.3062012, -0.4577963, 0.0788884,  0.0000000,  0.0000000,  0.0000000,  0.0000000,  0.0000000,  0.0000000,
    0.2348637,  -0.6468444, 0.5326089,  -1.1455078, -0.7392578, -0.4892578, 0.3501787,  -0.3067734, 0.7633391,
    -0.0548738, -0.2229876, 0.1901956,  0.0000000,  0.0000000,  0.0000000,  0.3423123,  -0.2438247, 0.7133107,
    0.0000000,  0.0000000,  0.0000000,  -0.5433386, -0.2035439, 0.1720781,  0.0681002,  -0.3809553, 0.3087074,
    -1.4362476, -0.2170975, -0.6903683, -1.4837001, -0.1870783, -0.7386832, 0.1988960,  -0.2991728, 0.2809972,
    0.6391653,  0.4117955,  0.4812455,  0.1664761,  -0.0207353, 0.3086893,  0.0000000,  0.0000000,  0.0000000,
    0.0000000,  0.0000000,  0.0000000,  -0.7568413, -0.2586499, -0.0503947, -0.3376717, -0.2964922, 0.3605412};
const std::vector<float> b_expected_bf16{
    -0.6567150, -0.8062826, -0.2751328, 0.2832990,  -0.4037335, 0.7580923,  0.0000000,  0.0000000,  0.0000000,
    -0.3031052, -0.4550809, 0.0798859,  0.0000000,  0.0000000,  0.0000000,  0.0000000,  0.0000000,  0.0000000,
    0.2346915,  -0.6483818, 0.5311460,  -1.1406250, -0.7382812, -0.4882812, 0.3487657,  -0.3117063, 0.7590149,
    -0.0528373, -0.2207487, 0.1906805,  0.0000000,  0.0000000,  0.0000000,  0.3428767,  -0.2424208, 0.7123019,
    0.0000000,  0.0000000,  0.0000000,  -0.5436146, -0.2029695, 0.1712406,  0.0709726,  -0.3761242, 0.3097137,
    -1.4329034, -0.2173671, -0.6872680, -1.4805195, -0.1869175, -0.7356551, 0.2004494,  -0.2952565, 0.2821040,
    0.6350783,  0.4094841,  0.4791645,  0.1658584,  -0.0205714, 0.3079271,  0.0000000,  0.0000000,  0.0000000,
    0.0000000,  0.0000000,  0.0000000,  -0.7585253, -0.2585034, -0.0529847, -0.3392420, -0.2962329, 0.3577717};
// SparseAttention case C: R=4 qbs=3 causal=True
const std::vector<float> c_q{0.6640,  -0.8778, -0.5682, 0.1580,  0.2128,  1.0498,  0.5322,  0.0166,
                             -0.0823, -0.9106, -0.2272, 0.1293,  1.3479,  -0.8430, -0.3085, 0.3419,
                             2.2967,  0.4195,  0.8206,  -1.2894, -0.2556, 0.8969,  0.8038,  0.3327};
const std::vector<float> c_k{
    -1.1906, -1.3379, 0.2559,  -0.9419, -0.1311, 0.5988,  0.4725,  -0.1783, 0.8110,  0.4578,  0.4540,  0.5638,  1.9199,
    -1.3036, 1.1571,  -0.4309, 0.6298,  -0.0786, 0.0867,  -0.2974, 0.9185,  -1.6990, 1.2234,  -0.6264, -1.1889, 0.0414,
    0.8865,  0.5279,  2.1069,  -1.3942, 0.3024,  0.1052,  1.6319,  -2.2643, 1.8942,  -1.0955, 0.9367,  -1.2759, -0.3265,
    0.6810,  2.2889,  0.1252,  -1.2075, 0.8278,  -0.3941, -0.5549, -0.8913, -1.0615, 1.3503,  0.8146,  1.2238,  1.0173,
    -0.7031, -1.4930, -1.0231, 1.7235,  -0.6437, 0.9981,  -1.5296, 0.1624,  0.2501,  -0.5694, 0.1801,  -1.4113, 0.7975,
    -0.7429, -1.6566, -0.4243, -1.1488, 0.6509,  1.2838,  -1.6441, -0.1337, 0.2418,  0.2787,  -0.4801, -1.5733, 0.8507,
    0.3144,  0.7232,  -1.3978, 1.1396,  -0.4998, -0.4911, -0.2306, 0.3847,  1.4361,  -0.3256};
const std::vector<float> c_v{
    1.9055,  -0.3775, -1.4063, 0.8524,  -0.1564, 0.6432,  0.8213,  -0.3119, 0.2655,  -2.3952, 0.1248,  -1.0307, 0.2087,
    -0.0947, 0.1683,  -1.4767, -0.1312, 1.1684,  0.2614,  0.1136,  -0.1468, -1.6648, -0.3832, 0.6436,  0.9308,  1.5432,
    -1.3433, 0.0591,  -0.4684, -0.5623, 0.6873,  -0.7955, 1.8571,  -0.7158, 0.8648,  -1.6851, -3.0043, -1.4068, 0.5590,
    -0.4474, -0.4692, -1.9147, -0.3816, -0.3452, -1.8391, 0.1606,  2.5231,  -1.1876, 1.3811,  0.4825,  -0.9670, 1.4669,
    1.6090,  -1.1782, -0.0342, -1.2673, 1.7405,  -0.0592, -0.6120, 0.7096,  0.8846,  1.7156,  0.2086,  0.3031,  -0.9841,
    -1.3224, 1.6259,  -1.3306, -0.4394, -1.5635, -0.0879, -0.1603, 0.3639,  -0.6730, -0.4226, -0.6243, -0.0910, -1.3409,
    -0.2773, 1.5675,  -0.0088, -0.1198, 0.5623,  0.7008,  0.9718,  0.4932,  -0.7766, 0.5484};
const std::vector<int64_t> c_ids{1, 4294967296, -1};
const std::vector<int64_t> c_counts{3};
const std::vector<int64_t> c_key_length{11};
const std::vector<float> c_sinks{0.6173, -1.2841};
const std::vector<float> c_expected_f32{0.2730806,  -0.3535208, 0.2511857,  -0.4388866, -0.0112436, 0.0182257,
                                        -0.0169832, -0.1964304, -0.2140089, -0.5643100, 0.1274047,  -0.3585763,
                                        -0.2304626, -0.5026349, 0.7001554,  -0.5413076, 0.1074700,  -0.0969080,
                                        0.2935790,  -0.1979138, 0.1539657,  -0.5030893, -0.1101546, 0.4008670};
const std::vector<float> c_expected_f16{0.2729355,  -0.3536321, 0.2511542,  -0.4388711, -0.0111006, 0.0180316,
                                        -0.0170276, -0.1965311, -0.2140782, -0.5645260, 0.1273745,  -0.3585975,
                                        -0.2301770, -0.5024394, 0.6999371,  -0.5413593, 0.1074094,  -0.0971938,
                                        0.2935727,  -0.1980958, 0.1539726,  -0.5029929, -0.1100491, 0.4007116};
const std::vector<float> c_expected_bf16{0.2724292,  -0.3514258, 0.2494349,  -0.4381408, -0.0105316, 0.0181140,
                                         -0.0161358, -0.1981540, -0.2138128, -0.5629569, 0.1266917,  -0.3586102,
                                         -0.2302562, -0.5004408, 0.6988479,  -0.5395234, 0.1064389,  -0.0982332,
                                         0.2921945,  -0.1965306, 0.1538465,  -0.5027112, -0.1095743, 0.3991359};
// SparseAttentionIndexer case I1: R=2 KB=3
const std::vector<float> i1_q{
    -0.6225, -0.5503, 0.8603,  -0.2616, -0.2349, -0.8241, -0.4650, 0.4019,  1.2145,  0.3787,  -0.0637, -0.8220,
    -1.0272, 0.1915,  0.7564,  -1.6802, -1.9663, 1.2095,  -0.7631, -1.4346, 0.5962,  0.8709,  0.6402,  -1.4227,
    -0.4004, -0.0758, -0.2971, -0.3618, -1.2204, -0.4545, 1.3217,  1.2216,  0.7789,  -0.0523, 0.2207,  2.4085,
    0.6826,  -1.3249, -1.1442, 0.5416,  -1.6243, 2.2657,  -0.0632, -0.1495, 0.6671,  0.5073,  1.0776,  -0.7037,
    -0.8279, 1.4438,  0.2206,  -0.7970, 0.6149,  0.7805,  0.8301,  0.0482,  -0.7369, 1.2654,  -2.0980, -0.2351,
    1.3981,  0.6552,  -0.2999, 0.8732,  -0.4175, 0.1370,  -0.0140, -0.9676, 1.0409,  0.5309,  -0.6901, 0.4869,
    -0.3761, -0.6578, 1.0483,  -0.6727, 0.5866,  -0.2511, -1.1388, 0.1902,  1.2875,  0.5874,  1.7501,  -0.8058,
    1.1715,  0.0246,  -0.0477, 0.0902,  -1.3814, 0.1235,  0.3025,  0.7807,  -0.9602, -0.2079, -1.6488, -0.0010,
    -0.0947, -1.5136, 1.4753,  -0.5728, -0.0380, -0.3937, -1.2808, 0.2076,  -1.3531, -0.0693, -0.2521, -0.2935,
    -1.5373, -0.9199, 1.3578,  0.0080,  0.1650,  -0.6207, 1.5210,  -0.0522, 1.1413,  -0.4564, 1.0535,  0.9430};
const std::vector<float> i1_keys{
    -0.7107, 0.6588,  -1.3227, -0.3286, -1.2042, 0.0005,  1.1059,  0.2727,  -1.1747, -1.7393, 0.6511,  0.4808,
    -0.3975, -2.0164, 1.4985,  1.0728,  -1.3967, 1.1240,  1.9088,  -0.0592, 0.1442,  0.3261,  0.4373,  -0.5865,
    2.5730,  1.0968,  1.3314,  -0.0413, 1.4753,  0.3777,  0.6181,  2.2565,  0.8346,  0.3028,  -0.7922, 1.2951,
    -1.3754, -0.8664, -0.5156, 0.3431,  -0.4700, 0.1105,  -0.3657, 2.1559,  -0.3155, 1.1806,  -0.2980, -0.6154,
    -0.6624, 0.1528,  -0.6597, 0.3814,  0.3045,  -0.3408, -0.1152, 1.3658,  -0.0190, 0.1850,  -1.5065, -0.8767};
const std::vector<float> i1_weights{0.9496, 0.1268, 0.3948, 0.3543, 0.1371, 0.9314, 0.5205, 0.8794,
                                    0.9922, 0.4016, 0.1879, 0.6703, 0.9911, 0.1527, 0.9909, 0.3754,
                                    0.1353, 0.3612, 0.2687, 0.8055, 0.7838, 0.7505, 0.8445, 0.5688};
const std::vector<int64_t> i1_key_length{12, 7};
const std::vector<int32_t> i1_expected_indices{1, 2, 0,  2, 4, 3,  3, 4, 2, 2, 1, 4,
                                               0, 1, -1, 1, 0, -1, 0, 1, 2, 2, 0, 1};
const std::vector<int32_t> i1_expected_count{3, 3, 3, 3, 2, 2, 3, 3};
// SparseAttentionIndexer case I2: R=3 KB=2
const std::vector<float> i2_q{0.7969, -0.1717, 1.5694,  1.5900,  -2.2052, -1.4783, -0.2696, -1.4781, -0.7194, -0.9603,
                              0.4217, 0.3755,  -2.0797, 0.8856,  0.6744,  0.3045,  -0.2564, -1.1428, -0.1482, -0.3964,
                              1.1627, -1.0508, -0.6543, 1.2546,  1.6951,  -0.5413, 0.4720,  -0.4720, 0.0554,  0.8564,
                              0.3525, -0.0154, 1.4555,  0.7643,  0.7443,  0.7913,  -2.9527, 1.1038,  0.3408,  1.9119,
                              1.1546, 0.4144,  -0.0280, -0.9408, -1.0003, -0.7905, 1.9655,  -1.9868};
const std::vector<float> i2_keys{0.3880, 0.4639,  1.1469,  2.3275,  1.4523,  0.0281,  0.3907, 0.2079,
                                 0.7157, 0.3178,  0.4142,  0.9277,  1.4523,  0.0281,  0.3907, 0.2079,
                                 0.9296, 1.1060,  1.5763,  0.6796,  -0.6992, 1.0407,  0.0358, 0.1087,
                                 1.9506, -0.3240, -0.9418, -0.2807, -0.8800, -0.2664, 0.0330, -0.2794,
                                 1.9506, -0.3240, -0.9418, -0.2807, -1.1871, 1.1390,  0.2936, 0.9102};
const std::vector<int64_t> i2_key_length{15};
const std::vector<int32_t> i2_expected_indices{0, 2, 0, 1, 0, 1, 0, 1, 1, 3, 2, 1};
const std::vector<int32_t> i2_expected_count{2, 2, 2, 2, 2, 2};

template <class From>
ov::Tensor make_tensor(const element::Type& type, const Shape& shape, const std::vector<From>& values) {
    ov::Tensor tensor(type, shape);
    OPENVINO_ASSERT(tensor.get_size() == values.size(), "Test data size mismatch");
    auto fill = [&](auto* dst) {
        using To = std::remove_pointer_t<decltype(dst)>;
        std::transform(values.begin(), values.end(), dst, [](From x) {
            return static_cast<To>(x);
        });
    };
    switch (type) {
    case element::f32:
        fill(tensor.data<float>());
        break;
    case element::f16:
        fill(tensor.data<ov::float16>());
        break;
    case element::bf16:
        fill(tensor.data<ov::bfloat16>());
        break;
    case element::i32:
        fill(tensor.data<int32_t>());
        break;
    case element::i64:
        fill(tensor.data<int64_t>());
        break;
    default:
        OPENVINO_THROW("Unexpected element type ", type);
    }
    return tensor;
}

std::shared_ptr<op::v0::Parameter> make_parameter(const ov::Tensor& data, bool dynamic) {
    const auto rank = static_cast<int64_t>(data.get_shape().size());
    return std::make_shared<op::v0::Parameter>(data.get_element_type(),
                                               dynamic ? PartialShape::dynamic(rank) : PartialShape(data.get_shape()));
}

void set_tolerance(const element::Type& type, float& threshold, float& abs_threshold) {
    if (type == element::f32) {
        threshold = 1e-4f;
        abs_threshold = 1e-5f;
    } else {
        threshold = 1e-2f;
        abs_threshold = 1e-2f;
    }
}

struct SparseAttentionParams {
    std::string name;
    element::Type type;
    element::Type index_type;
    Shape q_shape, k_shape, v_shape, ids_shape;
    std::vector<float> q, k, v;
    std::vector<int64_t> ids, counts, key_length;
    std::optional<float> scale;
    std::vector<float> sinks;  // f32, independent of the activation type
    int64_t key_block_size;
    int64_t query_block_size;
    bool causal;
    std::vector<float> expected;
    bool dynamic = false;
    std::string error;  // non-empty: inference must fail with this text
};

class ReferenceSparseAttentionTest : public testing::TestWithParam<SparseAttentionParams>, public CommonReferenceTest {
public:
    void SetUp() override {
        const auto& p = GetParam();
        set_tolerance(p.type, threshold, abs_threshold);
        Shape counts_shape(p.ids_shape.begin(), p.ids_shape.end() - 1);
        inputData = {make_tensor(p.type, p.q_shape, p.q),
                     make_tensor(p.type, p.k_shape, p.k),
                     make_tensor(p.type, p.v_shape, p.v),
                     make_tensor(p.index_type, p.ids_shape, p.ids),
                     make_tensor(p.index_type, counts_shape, p.counts),
                     make_tensor(p.index_type, Shape{p.key_length.size()}, p.key_length)};
        if (p.scale)
            inputData.push_back(make_tensor(p.type, Shape{}, std::vector<float>{*p.scale}));
        if (!p.sinks.empty())
            inputData.push_back(make_tensor(element::f32, Shape{p.sinks.size()}, p.sinks));
        ParameterVector params;
        for (const auto& data : inputData)
            params.push_back(make_parameter(data, p.dynamic));
        const auto op = std::make_shared<op::v17::SparseAttention>(OutputVector(params.begin(), params.end()),
                                                                   p.key_block_size,
                                                                   p.query_block_size,
                                                                   p.causal);
        function = std::make_shared<Model>(OutputVector{op}, params);
        Shape out_shape = p.q_shape;
        out_shape.back() = p.v_shape.back();
        refOutData = {make_tensor(p.type, out_shape, p.expected)};
    }

    static std::string getTestCaseName(const testing::TestParamInfo<SparseAttentionParams>& obj) {
        const auto& p = obj.param;
        std::ostringstream result;
        result << p.name << "_type=" << p.type << "_index=" << p.index_type << "_causal=" << p.causal
               << "_dynamic=" << p.dynamic;
        return result.str();
    }
};

TEST_P(ReferenceSparseAttentionTest, CompareWithRefs) {
    const auto& error = GetParam().error;
    if (error.empty()) {
        Exec();
        return;
    }
    try {
        Exec();
        FAIL() << "Expected an error containing: " << error;
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find(error), std::string::npos) << e.what();
    }
}

// A: causal GQA (H 4, Hkv 2), 2 selection heads, query blocks of 2, L 5 over S 13 with 4-token blocks (the last
// block is incomplete), second sequence left-padded (key_length 9), duplicate block ids and empty rows.
SparseAttentionParams case_a(element::Type type, element::Type index_type, const std::vector<float>& expected) {
    return {"A", type, index_type, {2, 4, 5, 4}, {2, 2, 13, 4}, {2, 2, 13, 3}, {2, 2, 3, 3},
            a_q, a_k,  a_v,        a_ids,        a_counts,      a_key_length,  std::nullopt,
            {},  4,    2,          true,         expected,      false,         ""};
}

// B: non-causal MQA (Hkv 1), one selection head per query head, explicit scale, a block id past S / block size.
SparseAttentionParams case_b(element::Type type, const std::vector<float>& expected) {
    return {"B",
            type,
            element::i64,
            {1, 4, 6, 4},
            {1, 1, 10, 4},
            {1, 1, 10, 3},
            {1, 4, 6, 2},
            b_q,
            b_k,
            b_v,
            b_ids,
            b_counts,
            b_key_length,
            0.37f,
            {},
            3,
            1,
            false,
            expected,
            false,
            ""};
}

// C: causal with explicit scale and f32 sinks, one selection shared by 3 query tokens, i64 block ids 2^32 and -1
// that must select nothing (2^32 narrowed to i32 would wrap to block 0).
SparseAttentionParams case_c(element::Type type, const std::vector<float>& expected) {
    return {"C",
            type,
            element::i64,
            {1, 2, 3, 4},
            {1, 2, 11, 4},
            {1, 2, 11, 4},
            {1, 1, 1, 3},
            c_q,
            c_k,
            c_v,
            c_ids,
            c_counts,
            c_key_length,
            0.41f,
            c_sinks,
            4,
            3,
            true,
            expected,
            false,
            ""};
}

// D: two selected keys with equal logits and V near the f32 maximum. The result (2e38) is representable, so the
// reference must normalize the weights before multiplying by V instead of dividing an overflowed sum.
SparseAttentionParams case_d() {
    return {"D_large_v",
            element::f32,
            element::i64,
            {1, 1, 1, 1},
            {1, 1, 2, 1},
            {1, 1, 2, 1},
            {1, 1, 1, 1},
            {0.0f},
            {0.0f, 0.0f},
            {2e38f, 2e38f},
            {0},
            {1},
            {2},
            1.0f,
            {},
            2,
            1,
            false,
            {2e38f},
            false,
            ""};
}

// E: one key and key_block_size INT64_MAX. Block 0 holds only that key, so the work must stay bounded by it.
SparseAttentionParams case_e() {
    return {"E_huge_key_block",
            element::f32,
            element::i64,
            {1, 1, 1, 1},
            {1, 1, 1, 1},
            {1, 1, 1, 1},
            {1, 1, 1, 1},
            {0.5f},
            {0.25f},
            {3.0f},
            {0},
            {1},
            {1},
            std::nullopt,
            {},
            std::numeric_limits<int64_t>::max(),
            1,
            false,
            {3.0f},
            false,
            ""};
}

std::vector<SparseAttentionParams> generateSparseAttentionParams() {
    std::vector<SparseAttentionParams> params{case_a(element::f32, element::i32, a_expected_f32),
                                              case_a(element::f16, element::i32, a_expected_f16),
                                              case_a(element::bf16, element::i64, a_expected_bf16),
                                              case_b(element::f32, b_expected_f32),
                                              case_b(element::f16, b_expected_f16),
                                              case_c(element::f32, c_expected_f32),
                                              case_c(element::f16, c_expected_f16),
                                              case_c(element::bf16, c_expected_bf16),
                                              case_d(),
                                              case_e()};
    auto dynamic = case_a(element::f32, element::i64, a_expected_f32);
    dynamic.dynamic = true;
    params.push_back(dynamic);

    // Invalid runtime values.
    for (int64_t count : {int64_t{-1}, int64_t{4}, int64_t{1} << 32}) {
        auto p = case_a(element::f32, element::i64, a_expected_f32);
        p.name = "A_bad_count_" + std::to_string(count < 0 ? 0 : count);
        p.counts[1] = count;
        p.error = "block_count";
        params.push_back(p);
    }
    auto long_key = case_a(element::f32, element::i64, a_expected_f32);
    long_key.name = "A_key_length_above_S";
    long_key.key_length[0] = 14;
    long_key.error = "key_length";
    params.push_back(long_key);
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_SparseAttention_With_Hardcoded_Refs,
                         ReferenceSparseAttentionTest,
                         testing::ValuesIn(generateSparseAttentionParams()),
                         ReferenceSparseAttentionTest::getTestCaseName);

struct SparseAttentionIndexerParams {
    std::string name;
    element::Type type;
    element::Type length_type;
    Shape q_shape, keys_shape;
    std::vector<float> q, keys, weights;  // weights empty: no index_weights input
    std::vector<int64_t> key_length;
    int64_t key_block_size;
    int64_t token_budget;
    std::vector<int32_t> expected_indices, expected_count;
    int64_t num_selection_heads = 1;
    bool dynamic = false;
    std::string error;
};

class ReferenceSparseAttentionIndexerTest : public testing::TestWithParam<SparseAttentionIndexerParams>,
                                            public CommonReferenceTest {
public:
    void SetUp() override {
        const auto& p = GetParam();
        const size_t N = p.q_shape[0], Hi = p.q_shape[1], L = p.q_shape[2];
        const auto KB = static_cast<size_t>(p.token_budget / p.key_block_size);
        inputData = {make_tensor(p.type, p.q_shape, p.q),
                     make_tensor(p.type, p.keys_shape, p.keys),
                     make_tensor(p.length_type, Shape{p.key_length.size()}, p.key_length)};
        if (!p.weights.empty())
            inputData.push_back(make_tensor(p.type, Shape{N, L, Hi}, p.weights));
        ParameterVector params;
        for (const auto& data : inputData)
            params.push_back(make_parameter(data, p.dynamic));
        const auto op = std::make_shared<op::v17::SparseAttentionIndexer>(OutputVector(params.begin(), params.end()),
                                                                          p.key_block_size,
                                                                          p.token_budget,
                                                                          p.num_selection_heads);
        function = std::make_shared<Model>(op->outputs(), params);
        refOutData = {make_tensor(element::i32, Shape{N, 1, L, KB}, p.expected_indices),
                      make_tensor(element::i32, Shape{N, 1, L}, p.expected_count)};
    }

    static std::string getTestCaseName(const testing::TestParamInfo<SparseAttentionIndexerParams>& obj) {
        const auto& p = obj.param;
        std::ostringstream result;
        result << p.name << "_type=" << p.type << "_length=" << p.length_type << "_dynamic=" << p.dynamic;
        return result.str();
    }
};

TEST_P(ReferenceSparseAttentionIndexerTest, CompareWithRefs) {
    const auto& error = GetParam().error;
    if (error.empty()) {
        Exec();
        return;
    }
    try {
        Exec();
        FAIL() << "Expected an error containing: " << error;
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find(error), std::string::npos) << e.what();
    }
}

// I1: index weights, 2 sequences with key_length 12 and 7, so some rows see fewer than KB blocks (-1 tails).
SparseAttentionIndexerParams case_i1(element::Type type, element::Type length_type) {
    return {"I1",
            type,
            length_type,
            {2, 3, 4, 5},
            {2, 6, 5},
            i1_q,
            i1_keys,
            i1_weights,
            i1_key_length,
            2,
            6,
            i1_expected_indices,
            i1_expected_count,
            1,
            false,
            ""};
}

// I2: unit weights, key_length [1] shared by both sequences, block 3 equal to block 1 (tie: lower index first),
// and a query whose every dot product is negative (all scores 0).
SparseAttentionIndexerParams case_i2(element::Type type, element::Type length_type) {
    return {"I2",
            type,
            length_type,
            {2, 2, 3, 4},
            {2, 5, 4},
            i2_q,
            i2_keys,
            {},
            i2_key_length,
            3,
            6,
            i2_expected_indices,
            i2_expected_count,
            1,
            false,
            ""};
}

std::vector<SparseAttentionIndexerParams> generateSparseAttentionIndexerParams() {
    std::vector<SparseAttentionIndexerParams> params{case_i1(element::f32, element::i32),
                                                     case_i1(element::f16, element::i64),
                                                     case_i1(element::bf16, element::i32),
                                                     case_i2(element::f32, element::i64),
                                                     case_i2(element::f16, element::i32),
                                                     case_i2(element::bf16, element::i64)};
    auto dynamic = case_i1(element::f32, element::i64);
    dynamic.dynamic = true;
    params.push_back(dynamic);

    auto heads = case_i2(element::f32, element::i32);
    heads.name = "I2_two_selection_heads";
    heads.num_selection_heads = 2;
    heads.error = "num_selection_heads";
    params.push_back(heads);
    auto negative = case_i2(element::f32, element::i32);
    negative.name = "I2_negative_key_length";
    negative.key_length = {-1};
    negative.error = "key_length";
    params.push_back(negative);
    return params;
}

INSTANTIATE_TEST_SUITE_P(smoke_SparseAttentionIndexer_With_Hardcoded_Refs,
                         ReferenceSparseAttentionIndexerTest,
                         testing::ValuesIn(generateSparseAttentionIndexerParams()),
                         ReferenceSparseAttentionIndexerTest::getTestCaseName);

}  // namespace
