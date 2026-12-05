from shared import npz, require
import numpy as np

def check_prediction(dataset, pred, test, ref):
    require(pred['conditions'].tolist() == test, f'{dataset} test order')
    require(np.array_equal(pred['genes'], ref['genes']) and np.array_equal(pred['reference'], ref['reference']),
            f'{dataset} genes/reference')
    require(pred['y_pred'].shape == (len(test), 2000) and np.isfinite(pred['y_pred']).all(), f'{dataset} predictions')
    if 'explicit_branch' in pred:
        require(not np.any(pred['explicit_branch']), f'{dataset} SPED explicit branch')
