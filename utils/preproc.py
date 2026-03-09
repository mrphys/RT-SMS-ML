#Imports
import tensorflow as tf
import gc
import tensorflow_mri as tfmri
import matplotlib.pyplot as plt
import tensorflow_nufft as tfft
import math
tf.config.run_functions_eagerly(False)

def preproc(kspace='', traj='', dens='', image_shape='', accfactor='', architecture='', multicoil='', 
            multiphase='', number_of_coils='', only_undersample='', complex_input_output='', num_simu_SMS_slices='', 
            interleaves='', prospective='', num_timeframes_2_use='', alternate='', isocenter='', return_kspace='', 
            parity=''):
    """ Function for preprocessing training data and prospective data for an
        artifact suppression network for spiral SMS artifacts.

        Parameters:  
        - kspace = The k-space for preprocessing. 
        - traj = The spiral trajectory for preprocessing.
        - dens = The density compensation weights. 
        - image_shape = The image shape.
        - accfactor = The acceleration factor (e.g. 2 for SMS-2). 
        - architecture = String stating the choice of architecture (currently only supports '3DUNet') 
        - multicoil = Boolean stating if we want to use multicoil data for training.
        - multiphase = Boolean stating if we want to use multiphase data for training.
        - number_of_coils = The number of coils to use for training. 
        - only_undersample = Boolean staing if we want to test the network with only in-plane undersampling and no SMS.
        - complex_input_output = Boolean list stating if input and output should be complex (First element: Input, Second element: Output). 
        - num_simu_SMS_slices = Number of simultaneously processed SMS slices.
        - interleaves = Number of interleaves of the full trajectory to use. 
        - prospective = Boolean stating if the current dataset is a prospective dataset or not. 
        - num_timeframes_2_use = Number of timeframes to be used. 
        - alternate = Boolean stating if we want the simulated blip pattern to alternate in sign between timeframes or not. 
        - isocenter = The position of the isocenter relative to two SMS-2 slices (1: centre of slice 1, 2: centre of slice 2).
        - return_kspace = Boolean indicating if the function should return the processed k-space instead of image tensors. 
        - parity = The parity indicating the sign of blip pattern in the first timeframe (Can have the values 65535.0 or 1).

        Returns:
        - zfill: The zero-filled preprocessed image tensor (height, width, slice_acceleration).
        - image: The corresponding ground-truth image tensor (height, width, slice_acceleration).
    """
    #--------------------Function definitions-------------------
    def nrmlz(im): 
        """Z-score normalization function for images.

        Parameters:
        - im: The input image tensor.
    
        Returns:
        - The normalized input image tensor.
        """
        return (im - tf.math.reduce_min(im))/(tf.math.reduce_max(im) - tf.math.reduce_min(im)) #Max-min-normalization
    
    def nrmlz_cpx(im): #Normalize 
        """Z-score normalization function for complex data. Slices are normalized independently.
           Assumes [timeframes, slices, coils, height, width]).

        Parameters:
        - im: The input complex image tensor.
    
        Returns:
        - im_nrmlz = The normalized input image.
        """
        im_nrmlz = tf.TensorArray(dtype=tf.complex64, size=im.shape[1])
        for slice in range(0, im.shape[1]):
            mag = nrmlz(tf.math.abs(im[:, slice,...])) #Normalize the magnitude component of the image
            pha = tf.math.angle(im[:, slice, ...])
            im_nrmlz = im_nrmlz.write(slice, tf.complex(mag * tf.cos(pha), mag * tf.sin(pha))) #Recreate the image from its components
        im_nrmlz = im_nrmlz.stack()
        im_nrmlz = tf.transpose(im_nrmlz, [1,0,2,3,4])
        return im_nrmlz
    
    def even_odd(index): 
        """Function for determining if a timeframe index is even or odd, and returning different signs based on this.

        Parameters:
        - index: The timeframe index.
    
        Returns:
        - The sign of the timeframe index.
        """
        return tf.cast(tf.where(tf.math.equal(tf.math.mod(index, 2), 0), -1, 1), tf.float32)

    def blip(kspace, acc, slice, unblip, index, isocenter, parity): 
        """Function for applying a simulated gradient blip pattern to a k-space tensor.

        Parameters:
        - kspace: The input k-space.
        - acc: The acceleration factor (only 2 is supported).
        - slice: The slice position index integer of the two SMS-2 slices (1 or 2).
        - unblip: Boolean indicating if we want to undo a blip pattern (by applying the conjugate phase) or not. 
        - index: The current timeframe index (integer).  
        - isocenter: The position of the isocenter relative to two SMS-2 slices (1: centre of slice 1, 2: centre of slice 2).
        - parity: The parity indicating the sign of blip pattern in the first timeframe (Can have the values 65535.0 or 1).
    
        Returns:
        - kspace: The k-space with the blip pattern applied.
        - phase_map: The phase map containg the blip pattern.
        """
        conjugate_phase_map = tf.zeros_like(kspace, dtype=tf.float32)
        if alternate:
            eo = even_odd(index)
        else:
            eo = 1
        if acc == 2:
            parity_sign = -1 if parity == 1 else 1 #Parity -1 (saved as 65535.0) gives the sign 1, parity 1 gives the sign -1 (specific for SMS-2)
            if slice == 1:
                constant_phase_from_scanner = 0 
            elif slice == 2:
                constant_phase_from_scanner = -math.pi 
            arm_1 = (math.pi / 2)*eo*(slice-isocenter)*parity_sign + constant_phase_from_scanner 
            arm_2 = -(math.pi / 2)*eo*(slice-isocenter)*parity_sign  + constant_phase_from_scanner 
            conjugate_phase_map = tf.where(tf.range(tf.shape(kspace)[-1]) % 2 == 0, conjugate_phase_map + tf.constant(arm_1, dtype=tf.float32), conjugate_phase_map) 
            conjugate_phase_map = tf.where(tf.range(tf.shape(kspace)[-1]) % 2 == 1, conjugate_phase_map + tf.constant(arm_2, dtype=tf.float32), conjugate_phase_map) 
        phase_map = conjugate_phase_map
        if unblip: #If the function is used to recover the specified slice, change the sign of the conjugate phase map
            conjugate_phase_map = -conjugate_phase_map
        mag = tf.math.abs(kspace)
        pha = tf.math.angle(kspace) + conjugate_phase_map
        kspace= tf.complex(mag * tf.cos(pha), mag * tf.sin(pha))
        if return_kspace:
            return kspace, phase_map
        else:
            return kspace  
    
    def prospective_blip(kspace, acc, slice, unblip, return_kspace, parity): 
        """Function for applying a simulated conjugate gradient blip pattern to a k-space tensor, 
           allowing alternating signs for blip patterns between timeframes.

        Parameters:
        - kspace: The input k-space.
        - acc: The acceleration factor (only 2 is supported).
        - slice: The slice position index integer of the two SMS-2 slices (1 or 2).
        - unblip: Boolean indicating if we want to undo a blip pattern (by applying the conjugate phase) or not. 
        - index: The current timeframe index (integer).  
        - return_kspace: 
        - parity: The parity indicating the sign of blip pattern in the first timeframe (Can have the values 65535.0 or 1).
    
        Returns:
        - kspace: The k-space with the blip pattern applied.
        - phase_map: The phase map containg the blip pattern.
        """
        blipped_kspace = tf.TensorArray(dtype=tf.complex64, size=kspace.shape[0])
        for q in range(0,kspace.shape[0]): #Loop over timeframes
            if return_kspace:
                kspace_blip, phase_map = blip(kspace[q,...], acc, slice, unblip, q, isocenter, parity)
            else:
                kspace_blip = blip(kspace[q,...], acc, slice, unblip, q, isocenter, parity)
            blipped_kspace = blipped_kspace.write(q,kspace_blip)
        blipped_kspace = blipped_kspace.stack() 
        if return_kspace:
            return blipped_kspace, phase_map
        else:
            return blipped_kspace
    #--------------------End of function definitions-------------------

    #Configure the trajectory
    if interleaves > 1:
        #Stack the interleaved spirals until we reach the number of timeframes 
        repeats = int(num_timeframes_2_use // interleaves) + 1  # Calculate the number of repetitions of traj needed to fill the number of timeframes
        expanded_tensor = tf.tile(traj, tf.concat([[repeats], tf.ones(tf.rank(traj) - 1, dtype=tf.int32)], axis=0)) 
        traj_temp = expanded_tensor[:num_timeframes_2_use, ...]

        #Reshape the trajectory
        traj_temp = tf.transpose(traj_temp, [1,2,3,0])
        traj_shape = tf.shape(traj_temp)
        traj_temp = tf.reshape(traj_temp, (traj_shape[0]*traj_shape[1],traj_shape[2],traj_shape[3]))
        traj_temp = tf.transpose(traj_temp, [2,0,1])
        traj_input = tf.expand_dims(traj_temp, axis=-3)
        traj_input = tf.expand_dims(traj_input, axis=-3)

        #Delete variables that are not used anymore to avoid filling up memory
        del expanded_tensor
        gc.collect()
    else:
        traj_shape = tf.shape(traj)
        traj_temp = tf.reshape(traj, (traj_shape[0]*traj_shape[1], traj_shape[2]))
        traj_input = tf.expand_dims(traj_temp, axis=-3)
        traj_input = tf.expand_dims(traj_input, axis=-4)
    
    #If we are synthesizing training data and not pushing prospective data through
    if not prospective: 
        image_tarray = tf.TensorArray(dtype=tf.complex64, size=kspace.shape[0]) 
        for t in range(0, kspace.shape[0]):
            #------------------RESAMPLE TO SPIRAL----------------------
            image_temp = tfmri.signal.ifft(kspace[t,...], axes=[-2, -1], norm='ortho', shift=True) #FULLY SAMPLED MULTICOIL IMAGE
            image_tarray = image_tarray.write(t, image_temp)
            del image_temp
            gc.collect()
        image = image_tarray.stack()
        image_temp = image
        kspace = tfmri.signal.fft(tf.cast(image_temp, tf.complex64), axes=[-2, -1], norm='ortho', shift=True) 
        rskspace = tfft.nufft(tf.cast(image_temp, tf.complex64),
                        traj_input,
                        transform_type='type_2',
                        fft_direction='forward')
        #-------------------------RESHAPE KSPACE---------------
        rskspace_shape = tf.shape(rskspace)
        rskspace = tf.reshape(rskspace, (rskspace_shape[0], rskspace_shape[1], rskspace_shape[2], traj_shape[0], traj_shape[1]))
        #----------------------------------------------------------

        #Delete variables that are not used anymore to avoid filling up memory
        del image_temp
        gc.collect()

        #Perform blipping
        kspace_gt_tf = tf.TensorArray(dtype=tf.complex64, size=num_timeframes_2_use) #For the inner for-loop, allowing separation of slices and timeframes
        kspace_mb_tf = tf.TensorArray(dtype=tf.complex64, size=num_timeframes_2_use) #For the inner for-loop, allowing separation of slices and timeframes
        for j in range(0, num_timeframes_2_use): #Note: limited by num_timeframes_2_use, which is set in the config

            if accfactor == 1:
                sl1_recov = rskspace[j, 0, ...]
                sl1_gt = kspace[j, 0, ...]
                sl1_recov = tf.expand_dims(sl1_recov, axis=0)
                sl1_gt = tf.expand_dims(sl1_gt, axis=0)
                kspace_mb_tf = kspace_mb_tf.write(j,sl1_recov)
                kspace_gt_tf = kspace_gt_tf.write(j,sl1_gt)

                #Delete variables that are not used anymore to avoid filling up memory
                del sl1_gt, sl1_recov
                gc.collect()

            elif accfactor == 2:
                sl1 = rskspace[j, 0, ...] 
                sl1_gt = kspace[j, 0, ...]          
                sl2 = rskspace[j, 1, ...] 
                sl2_gt = kspace[j, 1, ...] 

                if only_undersample:    
                    sl1_recov = sl1 
                    sl2_recov = sl2
                else:
                    sl_acquired = blip(sl1, accfactor, 1, 0, j, isocenter, parity) + blip(sl2, accfactor, 2, 0, j, isocenter, parity) 
                    sl1_recov = blip(sl_acquired, accfactor, 1, 1, j, isocenter, parity) #Corresponds to the above slice with conjugate phase applied
                    sl2_recov = blip(sl_acquired, accfactor, 2, 1, j, isocenter, parity) #Corresponds to the above slice with conjugate phase applied

                sl1_recov = tf.expand_dims(sl1_recov, axis=0)
                sl2_recov = tf.expand_dims(sl2_recov, axis=0)
                sl1_gt = tf.expand_dims(sl1_gt, axis=0)
                sl2_gt = tf.expand_dims(sl2_gt, axis=0)
                kspace_mb_tf = kspace_mb_tf.write(j, tf.concat((sl1_recov, sl2_recov), axis=0))
                kspace_gt_tf = kspace_gt_tf.write(j, tf.concat((sl1_gt, sl2_gt), axis=0))

                #Delete variables that are not used anymore to avoid filling up memory
                del sl1_gt, sl2_gt, sl1_recov, sl2_recov
                gc.collect()

        #Stack slices
        kspace_mb = tf.expand_dims(kspace_mb_tf.stack(), axis = 0) #Stacks individual examples along a batch dimension 0 
        kspace_gt = tf.expand_dims(kspace_gt_tf.stack(), axis = 0) #Stacks individual examples along a batch dimension 0 
        if multiphase and num_simu_SMS_slices == 1: #Stack the SMS slices and slice positions together along dim 1
            kspace_mb = tf.transpose(kspace_mb, [0,2,1,3,4,5])
            kspace_gt = tf.transpose(kspace_gt, [0,2,1,3,4,5])
            kspace_mb_4_reshape = tf.shape(kspace_mb)
            kspace_gt_4_reshape = tf.shape(kspace_gt)
            kspace_mb = tf.reshape(kspace_mb, (kspace_mb_4_reshape[0]*kspace_mb_4_reshape[1], kspace_mb_4_reshape[2],kspace_mb_4_reshape[3],kspace_mb_4_reshape[4],kspace_mb_4_reshape[5]))
            kspace_gt = tf.reshape(kspace_gt, (kspace_gt_4_reshape[0]*kspace_gt_4_reshape[1],kspace_gt_4_reshape[2],kspace_gt_4_reshape[3],kspace_gt_4_reshape[4],kspace_gt_4_reshape[5]))
            kspace_mb = tf.transpose(kspace_mb, [1,0,2,3,4])
            kspace_gt = tf.transpose(kspace_gt, [1,0,2,3,4])
        else: #Stack the timeframes and slice positions together along dim 0
            kspace_mb_4_reshape = tf.shape(kspace_mb)
            kspace_gt_4_reshape = tf.shape(kspace_gt)
            kspace_mb = tf.reshape(kspace_mb, (kspace_mb_4_reshape[0]*kspace_mb_4_reshape[1],kspace_mb_4_reshape[2],kspace_mb_4_reshape[3],kspace_mb_4_reshape[4],kspace_mb_4_reshape[5]))
            kspace_gt = tf.reshape(kspace_gt, (kspace_gt_4_reshape[0]*kspace_gt_4_reshape[1],kspace_gt_4_reshape[2],kspace_gt_4_reshape[3],kspace_gt_4_reshape[4],kspace_gt_4_reshape[5]))

        #Clear the unused kspace from memory
        del kspace
        gc.collect()
    else:
        kspace_mb = kspace[:, :, :, :traj.shape[1], :] #Make sure that the input kspace has the following shape: [timeframes, slices, coils, points, arms]
        kspace_gt = []
        
        #Perform blipping 
        if accfactor == 1:
            if return_kspace:
                sl1_recov, phase_map = prospective_blip(kspace_mb, accfactor, 1, 1, return_kspace, parity) #Corresponds to the above slice with conjugate phase applied
                phase_map = tf.expand_dims(phase_map, axis=1)
            else:
                sl1_recov = prospective_blip(kspace_mb, accfactor, 1, 1, return_kspace, parity) #Corresponds to the above slice with conjugate phase applied
            kspace_mb = sl1_recov
        elif accfactor == 2:
            if return_kspace:
                sl1_recov, phase_map_sl1 = prospective_blip(kspace_mb, accfactor, 1, 1, return_kspace, parity) #Corresponds to the above slice with conjugate phase applied
                sl2_recov, phase_map_sl2 = prospective_blip(kspace_mb, accfactor, 2, 1, return_kspace, parity) #Corresponds to the above slice with conjugate phase applied
                phase_map = tf.concat([tf.expand_dims(phase_map_sl1, axis=1), tf.expand_dims(phase_map_sl2, axis=1)], axis=1)
            else:
                sl1_recov = prospective_blip(kspace_mb, accfactor, 1, 1, return_kspace, parity) #Corresponds to the above slice with conjugate phase applied
                sl2_recov = prospective_blip(kspace_mb, accfactor, 2, 1, return_kspace, parity) #Corresponds to the above slice with conjugate phase applied
            kspace_mb = tf.concat([sl1_recov, sl2_recov], 1, 0)

    #Make fully sampled multicoil image from coil compressed data
    image_2_stack = tf.TensorArray(dtype=tf.complex64, size=kspace_mb.shape[1])  #Slice-by-slice processing to avoid kernel crashes
    zfill_2_stack = tf.TensorArray(dtype=tf.complex64, size=kspace_mb.shape[1]) #Slice-by-slice processing to avoid kernel crashes
    if return_kspace:
        kspace_2_stack = tf.TensorArray(dtype=tf.complex64, size=kspace_mb.shape[1]) #Slice-by-slice processing to avoid kernel crashes 
    for slice_ind in range(0, kspace_mb.shape[1]):
        Coil_compressor = tfmri.coils.CoilCompressorSVD(coil_axis=1,out_coils=number_of_coils)
        if not prospective:
            kspace_gt_temp = kspace_gt[:, slice_ind, ...]
            
            #Apply coil compression to the kspace and the undersampled kspace
            Coil_compressor.fit(kspace_gt_temp) 
            kspace_gt_cc= Coil_compressor.transform(kspace_gt_temp)

            image = tfmri.signal.ifft(kspace_gt_cc, shape=image_shape, axes=[-2, -1], norm='ortho', shift=True) 
            image_2_stack = image_2_stack.write(slice_ind,image)

        #SYNTHETIC/PROSPECTIVE K-SPACE
        kspace_mb_temp = kspace_mb[:, slice_ind, ...]

        #Get zero-filled _image_ from resampled k-space after reshaping the multiband kspace
        rskspace_mb_shape = kspace_mb_temp.shape
        rskspace_mb = tf.reshape(kspace_mb_temp, (rskspace_mb_shape[0],rskspace_mb_shape[1],rskspace_mb_shape[2]*rskspace_mb_shape[3]))

        #------------------PERFORM DENSITY COMPENSATION BEFORE COIL COMPRESSION----------------------
        if interleaves > 1:
            dens = tfmri.sampling.estimate_density(traj_temp, image_shape,method="pipe")
            dens = tf.math.divide_no_nan(1.0,dens)
            dens = tf.expand_dims(dens, axis=-2)
        else:
            dens = tfmri.sampling.estimate_density(traj_temp, image_shape,method="pipe")
            dens = tf.math.divide_no_nan(1.0,dens)
            dens = tf.expand_dims(dens, axis=-2)
            dens = tf.expand_dims(dens, axis=-2)
        if not return_kspace:
            rskspace_mb *= tf.cast(dens, tf.complex64) #Apply density compensation 

        #Perform coil compression
        if return_kspace:
            kspace_2_stack = kspace_2_stack.write(slice_ind, rskspace_mb) #Move below coil compressor if coil compression is to be used
        Coil_compressor.fit(rskspace_mb) 
        rskspace_mb_cc= Coil_compressor.transform(rskspace_mb)  

        #Perform NUFFT
        if interleaves > 1:
            traj_input = traj_input[:num_timeframes_2_use, ...]
        zfill = tfft.nufft(rskspace_mb_cc, traj_input[:,0,...], #Skip the slice dimension for the trajectory
                            grid_shape=image_shape,
                            transform_type='type_1',
                            fft_direction='backward')
        zfill_2_stack = zfill_2_stack.write(slice_ind, zfill)

    #Perform necessary transpositions
    if return_kspace:
        kspace_to_return = kspace_2_stack.stack() 
        return kspace_to_return, phase_map    
    zfill = zfill_2_stack.stack() 
    zfill = tf.transpose(zfill, [1,0,2,3,4])
    if prospective:
        image = []
    else:
        image = image_2_stack.stack() 
        image = tf.transpose(image, [1,0,2,3,4])

    #Clear unused variables from memory
    del rskspace_mb_cc, image_2_stack, zfill_2_stack
    if not prospective:
        del kspace_gt_cc, rskspace
    gc.collect()

    #Normalize
    if not prospective:
        if not complex_input_output[1]:
            image = tfmri.coils.combine_coils(image, coil_axis=2) #Combine coils of ground truth image
            image = tf.abs(image) #If not complex, just take the absolute 
            image = tf.expand_dims(image, axis = 2) #Also add the empty channel dimension
            image = nrmlz(image)
    if complex_input_output[0]: #Checks if the input should be complex
        zfill = nrmlz_cpx(zfill) #Normalize complex data by normalizing the magnitude component
        zfill_complex = zfill
        real_part = tf.math.real(zfill)
        imaginary_part = tf.math.imag(zfill)
        zfill = tf.concat([real_part, imaginary_part], axis=2) #Stack the real and imaginary parts along the channel dimension
    else:
        zfill = tf.abs(zfill) #If not complex, just take the absolute 

    #Combine coils of zero-filled image for debugging
    if not multicoil:
        zfill = tfmri.coils.combine_coils(zfill, coil_axis=2)

    #Normalization if the input is not complex
    if not complex_input_output[0]:
        zfill = nrmlz(zfill)

    #Additional transposition of the output variables
    if (not multicoil) and (architecture != '3DUNet'):
        if not prospective:
            image = tf.transpose(image, [0,2,3,1])
        zfill = tf.transpose(zfill, [0,2,3,1])

    #If we are using a 3D U-Net
    if architecture == '3DUNet':
        if multicoil:
            if not prospective:
                image = tf.transpose(image, [0,1,3,4,2])
            zfill = tf.transpose(zfill, [0,1,3,4,2])
            zfill_complex = tf.transpose(zfill_complex, [0,1,3,4,2])
        else:
            if not prospective:
                image = tf.transpose(image, [0,1,3,4,2])
            zfill = tf.expand_dims(zfill, axis=-1) #Add the channel dimension where the coil would have been
        
    #If we want to train the network to separately process the different slices, perform reshaping
    if num_simu_SMS_slices == 1:
        if architecture == '3DUNet':
            if multiphase:
                zfill = tf.transpose(zfill, [1,0,2,3,4])
                zfill_complex = tf.transpose(zfill_complex, [1,0,2,3,4])
                if not prospective:
                    image = tf.transpose(image, [1,0,2,3,4])
            else:
                zfill_4_reshape = tf.shape(zfill)
                zfill = tf.reshape(zfill, (zfill_4_reshape[0]*zfill_4_reshape[1],1, zfill_4_reshape[2],zfill_4_reshape[3],zfill_4_reshape[4]))
                if not prospective:
                    image_4_reshape = tf.shape(image)
                    image = tf.reshape(image, (image_4_reshape[0]*image_4_reshape[1],1, image_4_reshape[2],image_4_reshape[3],image_4_reshape[4]))

    if prospective: #For the prospective case where we have no ground truth, just do this
        image = zfill

    print('Input image shape: ' + str(zfill.shape))
    print('GT image shape: ' + str(image.shape))

    #Clear variables
    del kspace_mb, kspace_gt
    plt.close('all')
    
    return zfill, image #zfill: (height, width, slice_acceleration), image: (height, width, slice_acceleration)