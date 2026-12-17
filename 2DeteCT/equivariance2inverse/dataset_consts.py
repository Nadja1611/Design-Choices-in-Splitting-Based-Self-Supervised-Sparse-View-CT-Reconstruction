#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

def get_dataset_const(name):
    """
    The prfs and gains were calculated in the Jupyter notebooks:
        estimate_kernel_foam.ipynb
        estimate_kernel_2detect_mode1.ipynb
        estimate_kernel_2detect_mode2.ipynb
    The stds were calculated in:
        estimate_post_log_gaussian_stds.py
    """
    return {
        "prf_foam" : np.array([[1.35430265e-04, -4.19395136e-04,  9.87795476e-05, 3.93808274e-02, 1.64561347e-01, 5.92486022e-01, 1.64561347e-01, 3.93808274e-02, 9.87795476e-05, -4.19395136e-04,  1.35430265e-04]]),
        "prf_twodet_1_down1" : np.array([[0.00553719, 0.01118421, 0.02565282, 0.0636673, 0.15764087, 0.47263522, 0.15764087, 0.0636673, 0.02565282, 0.01118421, 0.00553719]]),
        "prf_twodet_2_down1" : np.array([[0.00605379, 0.0116055, 0.02625581, 0.06494084, 0.17586068, 0.43056676, 0.17586068, 0.06494084, 0.02625581, 0.0116055, 0.00605379]]),
        "prf_twodet_1_down2" : np.array([[0.00227873, 0.00285837, 0.00609562, 0.02269337, 0.15138075, 0.62938632, 0.15138075, 0.02269337, 0.00609562, 0.00285837, 0.00227873]]),
        "prf_twodet_2_down2" : np.array([[0.00301803, 0.0035132,  0.00717518, 0.02238486, 0.16076849, 0.60628048, 0.16076849, 0.02238486, 0.00717518, 0.0035132,  0.00301803]]),
        "prf_twodet_1_down4" : np.array([[0.00313301, 0.00296534, 0.00374875, 0.00377311, 0.09716053, 0.77843853, 0.09716053, 0.00377311, 0.00374875, 0.00296534, 0.00313301]]),
        "prf_twodet_2_down4" : np.array([[0.00496861, 0.00483261, 0.00549289, 0.00464182, 0.10080385, 0.75852045, 0.10080385, 0.00464182, 0.00549289, 0.00483261, 0.00496861]]),
        "gain_foam" : 1,
        "gain_twodet_1_down1" : 1.8981302136219,
        "gain_twodet_2_down1" : 4.732074421434795,
        "gain_twodet_1_down2" : 1.5496646019457343,
        "gain_twodet_2_down2" : 4.076230836689427,
        "gain_twodet_1_down4" : 1.1471907884733716,
        "gain_twodet_2_down4" : 3.126509760415836,
        "std_foam" : 0.053320933133363724,
        "std_foam_blur" : 0.034039173275232315,
        "std_foam_deconvolved" : 0.053451135754585266,
        "std_twodet_1_down1" : 0.09995122998952866,
        "std_twodet_1_down1_deconvolved" : 0.19998414814472198,
        "std_twodet_1_down2" : 0.09064124524593353,
        "std_twodet_1_down2_deconvolved" : 0.13597659766674042,
        "std_twodet_1_down4" : 0.07772398740053177,
        "std_twodet_1_down4_deconvolved" : 0.09831778705120087,
        "std_twodet_2_down1" : 0.016644291579723358,
        "std_twodet_2_down1_deconvolved" : 0.03170998767018318,
        "std_twodet_2_down2" : 0.015465660020709038,
        "std_twodet_2_down2_deconvolved" : 0.023335276171565056,
        "std_twodet_2_down4" : 0.013512374833226204,
        "std_twodet_2_down4_deconvolved" : 0.01725699007511139,
        }[name]