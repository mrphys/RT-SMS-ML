#!/usr/bin/env python
# coding: utf-8

#Imports of general libraries
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' 
import numpy as np
import tensorflow as tf
try:
    physical_devices = tf.config.experimental.list_physical_devices('GPU')
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
except:
    print('Running on CPU')
import tensorflow_mri as tfmri
import math
import gc
import numpy as np
import third_party_code.read_ocmr as read

def write_slices(kspace_full, filename, write_directory):
    #Hardcoded parameters
    num_timeframes_2_use = 24
    image_shape = [240, 240]

    numslices = tf.shape(kspace_full)[0]
    for i in range(0, numslices):

        #Select only the current slice
        kspace = kspace_full[i, ...]
        kspace = tf.expand_dims(kspace, axis=0)

        #If we are dealing with multislice data that allows multicoil training data to be created
        kspace = tf.transpose(kspace, [1, 0, 2, 3, 4]) #transpose to: timeframes, slices, coils, ksp1, ksp2

        #Extend the kspace if the number of timeframes is too low for the wanted number of timeframes
        if kspace.shape[0] < num_timeframes_2_use:
            n_missing_frames = max(num_timeframes_2_use - kspace.shape[0], 0) #Forces positive values
            full_repetitions = n_missing_frames // kspace.shape[0] #Number of full repetitions of axis 0 of k-space
            partial_repetition_frames = n_missing_frames % kspace.shape[0] #Number of partial repetitions
            kspace = tf.concat([kspace] * (full_repetitions + 1), axis=0) #Perform full concatenations
            if partial_repetition_frames > 0:
                kspace = tf.concat([kspace, kspace[:partial_repetition_frames,...]], axis=0) #Perform partial concatenations
            kspace = kspace[:num_timeframes_2_use, ...] #Only for reducing a non_repeated k-space
            gc.collect()
        else:
            kspace = kspace[:num_timeframes_2_use, ...] #Reduce the number of timeframes to maximum the desired number of frames
        
        image_tarray = tf.TensorArray(dtype=tf.complex64, size=kspace.shape[0]) #2024-01-13: Added/commented out this for testing: tf.TensorArray(dtype=tf.float32, size=kspace.shape[0])
        for t in range(0, kspace.shape[0]):
            #------------------CONVERT TO IMAGE SPACE----------------------
            image_temp = tfmri.signal.ifft(kspace[t,...], axes=[-2, -1], norm='ortho', shift=True) #FULLY SAMPLED MULTICOIL IMAGE
            image_temp =tf.transpose(image_temp, [0,2,3,1]) #2024-01-13: Added/commented out this for testing:  tf.transpose(tf.abs(image_temp), [0,2,3,1]) 

            #----------------Handle the Readout oversampling----------------
            RO = tf.shape(image_temp)[2]
            image_temp = image_temp[:, :, math.floor(RO/4):math.floor(RO/4*3), ...]
            #---------------------------------------------------------------

            #----------------Reshape via interpolation----------------------
            real_part = tf.math.real(image_temp) #Get real
            imag_part = tf.math.imag(image_temp) #Get imaginary
            resized_real = tf.image.resize(real_part, image_shape, antialias=True) #Resize real
            resized_imag = tf.image.resize(imag_part, image_shape, antialias=True) #Resize imaginary
            image_temp = tf.complex(resized_real, resized_imag) #Recombine after resizing
            #------------------------------------------------

            image_temp = tf.transpose(image_temp, [0,3,1,2])
            
            #Append image to image list
            image_tarray = image_tarray.write(t, image_temp)

            del image_temp
            gc.collect()

        image = image_tarray.stack()

        image_temp = image
        kspace = tfmri.signal.fft(tf.cast(image_temp, tf.complex64), axes=[-2, -1], norm='ortho', shift=True) #2024-07-16

        #Write this slice in the patient directory  
        patient_id = os.path.splitext(filename)[0]
        patient_dir = os.path.join(write_directory, patient_id)
        os.makedirs(patient_dir, exist_ok=True)

        # Define output path for the current slice
        slice_filename = patient_id + f"_slice_{i:03d}"
        slice_path = os.path.join(patient_dir, slice_filename)

        #Save the slice
        kspace_np = kspace.numpy() if isinstance(kspace, tf.Tensor) else kspace
        np.savez(slice_path + ".npz", kspace=kspace_np)

#Directories
read_directory = 'ocmr_subset'
write_directory = 'prepared_data_npz'

for filename in os.listdir(read_directory):
    if filename.endswith('.h5'):
        full_path = os.path.join(read_directory, filename)
        print(f"Reading file: {full_path}")

        kData,param = read.read_ocmr(full_path);
        print('Dimension of kData: ', kData.shape)
        print('kspace_dim of kData: ', str(param['kspace_dim']))

        #Remove unnecessary dimensions
        kspace = kData[:, :, 0, :, :, 0, :, 0, 0] #[kx, ky, coil, phase, slice]
        kspace = tf.transpose(kspace, [4, 3, 2, 1, 0]) #transpose to:  [slices, phases, coils, ky, kx]

        #Transform
        write_slices(kspace, filename, write_directory)

