"""Validation on the body model the original SENC ground truth was simulated with.

The validation GT of the SENC data (neural_cloth/simulation_hood_full/*.pc2) was simulated on SMPL NEUTRAL, while the
training configs use SMPL_FEMALE (as the original SENC config does). train.create_val_dataset builds the validation
sequences with the training body model, so we hand it a config copy in which only `smpl_model` is replaced.
Training samples are not affected.
"""
from copy import deepcopy

import train

VAL_SMPL = 'smpl/SMPL_NEUTRAL.pkl'  # relative to $HOOD_DATA/aux_data
_create_val_dataset = train.create_val_dataset


def create_val_dataset(config, modules, smpl_model=VAL_SMPL):
    print(f'validation body model = {smpl_model}')
    config = deepcopy(config)
    dataset_config = config.dataloader.dataset
    dataset_config[list(dataset_config.keys())[0]].smpl_model = smpl_model
    return _create_val_dataset(config, modules)


def patch_train():
    """Make train.main() validate on VAL_SMPL."""
    train.create_val_dataset = create_val_dataset
