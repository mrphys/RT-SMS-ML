#!/usr/bin/env python
# coding: utf-8

#Code for running inference with an artifact suppression network for spiral SMS artifacts. 
#Author: Dr. Julius Åkesson 

#Imports
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent)) #Add the directory containing inference.py to the Python path
from inference import inference #Import the inference function from inference.py
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--model",
        required=True,
        help="Full path to your trained model")
    args = parser.parse_args()
    model_dir = args.model

    #Define the necessary configurations for inference
    configs = [

        #Use the pre-trained model
        {
            'path': 'prospective_example.h5',
            'sens_maps_from_image': False,  
            'accfactor': 2,
            'read_separate_ref_scan': False,
            'separate_ref_scan': '',
            'use_full_kspace': True,
            'num_SMS_slices': 7, 
            'model_dir': '/workspaces/RT-SMS-ML/pretrained_model/sms_conjugate_phase_denoising_v1_20251030_144949', 
            'save_sub_folder': 'pretrained_model'
        },

        #Use your own model trained on the OCMR dataset
        {
            'path': 'prospective_example.h5',
            'sens_maps_from_image': False,  
            'accfactor': 2,
            'read_separate_ref_scan': False,
            'separate_ref_scan': '',
            'use_full_kspace': True,
            'num_SMS_slices': 7, 
            'model_dir': os.path.join('/workspaces/RT-SMS-ML/training', model_dir), #For example: 'sms_conjugate_phase_denoising_v1_20260103_222224', 
            'save_sub_folder': 'my_model'
        },
    ]

    #Loop over the slice indices and run the inference function for each slice
    import time
    start_time = time.time() 
    for config in configs:
        num_SMS_slices = config['num_SMS_slices']
        slice_indices = [3] #Note: Only one SMS-2 slice is used in this example (slices 3 and 10). For multi-slice, use: range(0, num_SMS_slices)  
        for slicepos in slice_indices:
            print(f"Running inference for slice index: {slicepos} with config: {config}")
            inference( 
                path=config['path'],
                sens_maps_from_image=config['sens_maps_from_image'],
                slicepos=slicepos,
                accfactor=config['accfactor'],
                read_separate_ref_scan=config['read_separate_ref_scan'],
                separate_ref_scan=config['separate_ref_scan'],
                use_full_kspace=config['use_full_kspace'],
                model_dir = config['model_dir'],
                save_sub_folder = config['save_sub_folder']
            )
    end_time = time.time() 
    elapsed = end_time - start_time
    print(f"Total reconstruction time: {elapsed:.2f} seconds")

if __name__ == "__main__":
    main()