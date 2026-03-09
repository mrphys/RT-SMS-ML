#Code for carrying out inference with an artifact suppression network for spiral SMS artifacts. 
#Author: Dr. Julius Åkesson 

#Imports
import os
import numpy as np
import tensorflow as tf
import tensorflow_mri as tfmri
import random
import matplotlib.pyplot as plt
import h5py
import math
import matplotlib.animation as ani
from utils.preproc import preproc 
from utils.off_centre_correction import off_centre_correction

#Device settings
os.environ['CUDA_VISIBLE_DEVICES'] = '0' 
try:
    physical_devices = tf.config.experimental.list_physical_devices('GPU')
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
except:
    print('Running on CPU')

def inference(path = '', sens_maps_from_image=False, slicepos = 0, accfactor = 2, 
read_separate_ref_scan = False, separate_ref_scan = '', use_full_kspace = True, model_dir='', save_sub_folder=''):
    """Function that performs inference and writes animations of reconstructed images to folder.

        Parameters:    
        - path: path string to the raw data file (relative to the mount of aviary-nas (resources))
        - sens_maps_from_image: boolean, if the off centre correction doesn't work, extract sens maps from image   
        - slicepos: integer, SMS slice position, Zero indexing
        - accfactor: integer, the acceleration factor (e.g. 2 for SMS-2)
        - read_separate_ref_scan: boolean, SINGLE SLICE: True, MULTISLICE: False
        - separate_ref_scan: path string, path to the raw data (.dat) file to use as the reference scan
        - use_full_kspace: boolean, SINGLE SLICE: False, MULTISLICE: True
    """

    #--------------------------FUNCTION DEFINITIONS---------------------------
    def ensure_shape(kspace_input, slicepos):
        """Function that makes the k-space has the following shape: [timeframes, slices, coils, points, arms]

        Parameters:
        - kspace_input: The input k-space
        - slicepos: The slice position to use (currently not used) 
    
        Returns:
        - kspace_input: The modified k-space
        - numslices: The number of slices for the current dataset
        """
        if len(kspace_input.shape) == 4: #If the k-space contains only one slice and thereby no slice dimension: [points, coils, arms, timeframes]
            kspace_input = tf.transpose(kspace_input, [3,1,0,2]) #[timeframes,coils,points,arms]
            kspace_input = tf.expand_dims(kspace_input, axis=1) #Add slice dimension
            numslices = 1 #Only one SMS slice
        elif len(kspace_input.shape) == 5:
            kspace_input = kspace_input[:, :, :, 0, :] #Note: If using more than one slicepos, use: kspace_input[:, :, :, slicepos, :]
            kspace_input = tf.transpose(kspace_input, [3,1,0,2]) #[timeframes,coils,points,arms]
            kspace_input = tf.expand_dims(kspace_input, axis=1) #Add slice dimension
            numslices = 14 #Note: In this case, only one slice is used, and therefore the value is hardcoded. Else, use: int(kspace.shape[3]*accfactor)
            print('Number of slices: ', numslices)
        elif len(kspace_input.shape) == 3: #If the k-space contains only one slice and thereby no slice dimension: [points, coils, arms, timeframes]
            kspace_input = tf.transpose(kspace_input, [1,0,2]) #[timeframes,coils,points,arms]
            kspace_input = tf.expand_dims(kspace_input, axis=0) #Add slice dimension
            kspace_input = tf.expand_dims(kspace_input, axis=0) #Add slice dimension
        return kspace_input, numslices
    
    def rotate_undersampled_trajectory(uint16Angle0, uint16Angle1, traj, lines_measured, interleaves, read_all_angles):
        """Function that rotates the spiral trajectory by the angle given from the prospective data.

        Parameters:
        - uint16Angle0, uint16Angle1: Angles read from the prospective data
        - traj: A single arm of the spiral trajectory
        - lines_measured: Number of lines measured
        - interleaves: Number of spiral interleaves used
        - read_all_angles: Boolean determining if we read all angles from prospective data or not
    
        Returns:
        - traj_output: The rotated trajectory
        """
        #Determine if all angles should be read from a variable or not
        if read_all_angles:
            angles = np.zeros(lines_measured*interleaves, dtype=np.float32)
            for i in range(0, lines_measured*interleaves): 
                temp = np.array([uint16Angle0[i], uint16Angle1[i]], np.int16)
                temp.dtype = np.float32
                angles[i] = temp
        else:
            angle = np.array([uint16Angle0[1], uint16Angle1[1]], np.int16) #Just get the angle of the second spiral and this will correspond to the angle you want to rotate with
            angle.dtype = np.float32

        #2D spiral trajectory (all angles)
        traj = traj[:,:,1] - 1j * traj[:,:,0]

        #Perform rotation
        traj_new = np.zeros([interleaves, traj.shape[0], lines_measured], dtype=np.complex64)
        for interleave in range(0,interleaves):
            if read_all_angles:
                cur_angle = -angles[interleave*lines_measured:interleave*lines_measured+lines_measured] 
                print(cur_angle*(180/math.pi))
            else:
                incremental_angle = (math.pi/180)*(180 / (((1+math.sqrt(5))/2) + (5-1)))*(180/math.pi) 
                cur_angle = -((math.pi/180)*np.linspace(0, 360, int(lines_measured+1)) + (math.pi/180)*interleave*incremental_angle) % (2*math.pi)
            for i in range(0, int(lines_measured)):
                traj_new[interleave,:,i] = traj[...,0] * np.exp(-1j*cur_angle[i]) 
        realtraj = np.real(traj_new)
        realtraj = realtraj[..., np.newaxis]
        imagtraj = np.imag(traj_new)
        imagtraj = imagtraj[..., np.newaxis]
        traj_output = np.concatenate((realtraj, imagtraj), axis = 3)
        return traj_output
    
    def nrmlz(im):
        """Z-score normalization function for images.

        Parameters:
        - im: The input image.
    
        Returns:
        - The normalized input image.
        """
        return (im - tf.math.reduce_min(im))/(tf.math.reduce_max(im) - tf.math.reduce_min(im)) #Max-min-normalization

    def plotVid(tensor):
        """Function for generating an animation from a tensor.

        Parameters:
        - tensor: The input tensor to plot.
    
        Returns:
        - animation.
        """
        frames = nrmlz(tensor)*255
        fig, ax = plt.subplots() #Create a figure and axis
        num_frames = tensor.shape[0]
        height, width = frames.shape[1], frames.shape[2]
        fig.set_size_inches(width / 80, height / 80)

        #Create an initial image
        im = ax.imshow(frames[0], cmap='gray', vmin=0, vmax=255)
        ax.axis('off')

        def updatefig(frame):
            im.set_array(frames[frame])
            return [im]

        animation = ani.FuncAnimation(fig, updatefig, frames=num_frames, 
        interval=100,  #Interval between frames in milliseconds
        blit=True)
        plt.tight_layout(pad=0.0, w_pad=0.0, h_pad=0.0)
        return animation

    def plot_video(image, zfill, pred,complex_input_output, recon_type, slice_indices):
        """Function for creating and writing an animation to mp4.

        Parameters:
        - image: the ground truth image.
        - zfill: The zero-filled image with that is given as input to the model.
        - pred: The predicted image given by the model.
        - complex_input_output: Booleans for determining if input and output are complex.
        - recon_type: String for indicating reconstruction type in filename.
        - slice_indices: Slice indices for the plotted slices - for adding to filename.
    
        Returns:
        - animation.
        """
        if complex_input_output[0]: #If zfill (input) is complex (real and imaginary parts stacked along coil dimension)
            zfill = tf.abs(tf.complex(zfill[..., :int(zfill.shape[-1]/2)], zfill[..., int(zfill.shape[-1]/2):]))
        if complex_input_output[1]: #If image (output) is complex (real and imaginary parts stacked along coil dimension)
            image_cpx = tf.abs(tf.complex(image[..., 0], image[..., 1]))
            image = tf.expand_dims(image_cpx, axis=-1) #Add the coil axis again
            if tf.size(tf.constant(pred)) != 0:
                pred_cpx = tf.abs(tf.complex(pred[..., 0], pred[..., 1]))
                pred = tf.expand_dims(pred_cpx, axis=-1) #Add the coil axis again
        for slice in range(0,image.shape[0]):
            image_disp = image[slice,:,:,:,0] #For the real part, switch to 1 for the imaginary
            zfill_disp = tfmri.coils.combine_coils(zfill[slice,...], coil_axis=-1) #Change this if you want a single coil instead
            if tf.size(tf.constant(pred)) == 0:
                catinhat = np.concatenate((nrmlz(zfill_disp), nrmlz(image_disp)), axis = 1) 
            else:
                catinhat =  nrmlz(image_disp) 
            animation = plotVid(catinhat)

            #Write the animation to file 
            basename = os.path.splitext(os.path.basename(path))[0]
            filename = basename + "-" + recon_type + "-" + str(slice_indices[slice]) + ".mp4"
            savedir_video = os.path.join('reconstructed_images', save_sub_folder + '/' + recon_type + '/') 
            os.makedirs(savedir_video , exist_ok=True)  #Create the directory if it doesn't exist
            animation.save(savedir_video + filename, writer='ffmpeg')
        return animation

    #-----------------------SET CONFIG----------------------
    #Seed configuration
    seed_value=1337
    random.seed(seed_value)
    np.random.seed(seed_value)
    tf.random.set_seed(seed_value)

    #Data preprocessing config
    only_undersample = False #For testing the network with only undersampling and no SMS
    multicoil = True #Use multicoil data
    multiphase = True #Use multiphase data
    complex_input_output = [True,False] #Stacks real and imaginary parts along the channel dimension (First element: Input, Second element: Output) 
    number_of_coils = 10 #Number of coils to use
    num_simu_SMS_slices = 1 #Number of simultaneously processed SMS slices  
    prospective = True
    alternate = False
    return_kspace = False
    read_all_angles = True #If we want to read all the angles from the exmple file or rotate based on interleave_index*num_interleaves/360

    #Model config (should be identical to the config in training.py)
    architecture = '3DUNet' #This is currently the only available option
    pool_size = [1, 2, 2] 
    filters = [64,92,128]

    #------------------------------------------------
    #Read the prospective example dataset from file
    with h5py.File(path, "r") as f:
        #K-space data
        kspace = f["data/kspace"][:]

        #Config parameters for trajectory
        lines_measured = f["config/lines_measured"][()]
        FOV = f["config/FOV"][()]
        dwell_time = f["config/dwell_time"][()]
        gradient_delay = f["config/gradient_delay"][()]
        vd_inner_cutoff = f["config/vd_inner_cutoff"][()]
        vd_outer_cutoff = f["config/vd_outer_cutoff"][()]
        vd_outer_density = f["config/vd_outer_density"][()]
        base_resolution = f["config/base_resolution"][()]
        vd_spiral_arms = f["config/vd_spiral_arms"][()]
        field_of_view = f["config/field_of_view"][()]
        max_grad_ampl = f["config/max_grad_ampl"][()]
        min_rise_time = f["config/min_rise_time"][()]
        vd_type = f["config/vd_type"][()]
        readoutOS = f["config/readoutOS"][()]
        larmor_const = f["config/larmor_const"][()]
        image_shape_from_scanner = f["config/image_shape_from_scanner"][:]
        lines_measured_input = f["config/lines_measured_input"][()]
        dInPlaneRot = f["config/dInPlaneRot"][()]
        sliceacc = f["config/sliceacc"][()]
        slice_thickness = f["config/slice_thickness"][()]
        parity = f["config/parity"][:]
        sPosition_dSag = [v[()] for k, v in f["/sPosition_dSag"].items()]
        sPosition_dCor = [v[()] for k, v in f["/sPosition_dCor"].items()]
        sPosition_dTra = [v[()] for k, v in f["/sPosition_dTra"].items()]
        sNormal_dSag = [v[()] for k, v in f["/sNormal_dSag"].items()]
        sNormal_dCor = [v[()] for k, v in f["/sNormal_dCor"].items()]
        sNormal_dTra = [v[()] for k, v in f["/sNormal_dTra"].items()]
        uint16Angle0 = f["config/uint16Angle0"][:]
        uint16Angle1 = f["config/uint16Angle1"][:]
    #------------------------------------------------

    #Ensure the shape of k-space
    kspace, numslices = ensure_shape(kspace, slicepos)
    print('Shape of k-space [timeframes, slices, coils, points, arms]: ' + str(kspace.shape))
    num_timeframes_2_use = kspace.shape[0] #Number of timeframes to use 
    interleaves = num_timeframes_2_use #Number of interleaves to use (if currently set this to be the same as the number of timeframes)

    #Read the number of slices in the stack and define the second slice position in the SMS-stack
    if accfactor == 1:
        slicepos_2 = 1
        print("Second slice position, for the reference scan and header reading: " + str(slicepos_2))
    elif accfactor == 2:
        if numslices == 1:
            slicepos_2 = 1
        else:
            slicepos_2 = int(slicepos+numslices/accfactor) 
        print("Second slice position, for the reference scan and header reading: " + str(slicepos_2))
    slice_indices = [slicepos, slicepos_2] 

    #Get the blip parity for this slice
    parity = parity[int((slicepos*lines_measured*num_timeframes_2_use))] 
    print('Blip parity for this slice: ', parity)

    #----Get trajectory----
    traj=tfmri.spiral_trajectory(
        base_resolution, vd_spiral_arms, field_of_view, 
        max_grad_ampl, min_rise_time, dwell_time,
        views=lines_measured_input,phases=1,
        vd_inner_cutoff=vd_inner_cutoff,
        vd_outer_cutoff=vd_outer_cutoff,
        vd_outer_density=vd_outer_density,
        gradient_delay=gradient_delay,vd_type=vd_type,readout_os=readoutOS,larmor_const=larmor_const)
    trajectory_from_scanner = traj[0,...]
    trajectory_from_scanner = np.transpose(trajectory_from_scanner, [1,0, 2])
    print(np.shape(trajectory_from_scanner))

    if interleaves > 1:
        rotated_trajectory = rotate_undersampled_trajectory(uint16Angle0, uint16Angle1, trajectory_from_scanner, lines_measured, interleaves, read_all_angles)
        trajectory_from_scanner = rotated_trajectory

    #Compute density compensation weights
    dens = tfmri.sampling.estimate_density(tf.expand_dims(tf.expand_dims(trajectory_from_scanner[0, :, 0, :], axis=0), axis=0), image_shape_from_scanner,method="pipe")

    #Stack the trajectory
    if num_timeframes_2_use > interleaves:
        repeats = int(num_timeframes_2_use // interleaves) + 1  #Calculate the number of repetitions of traj needed to fill the number of timeframes
        expanded_tensor = tf.tile(trajectory_from_scanner, tf.concat([[repeats], tf.ones(tf.rank(trajectory_from_scanner) - 1, dtype=tf.int32)], axis=0))
        trajectory_from_scanner = expanded_tensor[:num_timeframes_2_use, ...]

    #----Check in header if the axes are rotated 90 degrees, and in that case, do some magic with the trajectory axes---- 
    if dInPlaneRot is not None:
        if -135 < dInPlaneRot*(180/math.pi) < -45:
            print('Rotate 90 degrees clockwise')
            x = trajectory_from_scanner[..., 0]
            y = trajectory_from_scanner[..., 1]
            x_rot = y
            y_rot = -x
            trajectory_from_scanner = tf.stack([x_rot, y_rot], axis=-1)
        elif 135 > dInPlaneRot*(180/math.pi) > 45:
            print('Rotate 90 degrees counter-clockwise') 
            x = trajectory_from_scanner[..., 0]
            y = trajectory_from_scanner[..., 1]
            x_rot = -y
            y_rot = x
            trajectory_from_scanner = tf.stack([x_rot, y_rot], axis=-1)
    else: 
        print("dInPlaneRot not found in the header")

    #----Perform off-centre correction----
    kspace = off_centre_correction(image_shape=image_shape_from_scanner, FOV=FOV, sPosition_dSag=sPosition_dSag, 
                                   sPosition_dCor=sPosition_dCor, sPosition_dTra=sPosition_dTra, 
                                   sNormal_dSag=sNormal_dSag, sNormal_dCor=sNormal_dCor, sNormal_dTra=sNormal_dTra, 
                                   sliceacc = sliceacc, traj=trajectory_from_scanner[:kspace.shape[0],...], 
                                   data=kspace[:num_timeframes_2_use,...], slicepos=slicepos)

    #-----Define model configuration----
    config_model={'filters': filters, 
        'block_depth': 2,
        'kernel_size': 3,
        'activation': lambda x:tf.keras.activations.relu(x,alpha=0.1),
        'out_channels': accfactor,
        'out_activation': 'linear',
        'kernel_initializer': tf.keras.initializers.HeUniform(seed=1)}
    checkpoint_filepath=os.path.join(model_dir,'ckpt/saved_model')

    #Set the input shape
    input_shape=(None,int(base_resolution),int(base_resolution),accfactor)
    if architecture == '3DUNet':
        if multicoil:
            if complex_input_output[0]: #If the input is complex
                input_shape=(None, None, int(base_resolution),int(base_resolution),2*number_of_coils) 
            else: 
                input_shape=(None, None, int(base_resolution),int(base_resolution),number_of_coils)
        else:
            input_shape=(None, 24, int(base_resolution),int(base_resolution),1)
    image_inputs= tf.keras.Input(input_shape[1:])

    #Set properties of the loaded model
    if complex_input_output[1]: #If complex output
        config_model['out_channels']= 2 #Real and imaginary
    else:
        config_model['out_channels']= 1
    if architecture == '3DUNet':
        config_model['pool_size'] = pool_size
        outputs=tfmri.models.UNet3D(**config_model)(image_inputs)
    model=tf.keras.Model(inputs=image_inputs,outputs=outputs)
    model.load_weights(checkpoint_filepath)

    #----Determine the position of the isocenter by rotating slices according to the normal vector----
    dNormal = { 
        'dSag': sNormal_dSag[slicepos], 
        'dCor': sNormal_dCor[slicepos], 
        'dTra': sNormal_dTra[slicepos] 
    }

    #Extract slice position for slice 1 (given as coordinates in scanner coordinate system)
    dSag1 = sPosition_dSag[slicepos] 
    dCor1 = sPosition_dCor[slicepos] 
    dTra1 = sPosition_dTra[slicepos] 

    #Extract slice position for slice 2 (given as coordinates in scanner coordinate system)
    dSag2 = sPosition_dSag[slicepos_2] 
    dCor2 = sPosition_dCor[slicepos_2] 
    dTra2 = sPosition_dTra[slicepos_2] 

    #Convert sNormal and sPosition to numpy arrays
    normal_vector = np.array([dNormal['dSag'], dNormal['dCor'], dNormal['dTra']])
    print("normal_vector:", normal_vector)
    slice_origin1 = np.array([dSag1, dCor1, dTra1]) #Slice origin on rotated axis
    print("slice_origin1:", slice_origin1)
    slice_origin2 = np.array([dSag2, dCor2, dTra2]) #Slice origin on rotated axis
    print("slice_origin2:", slice_origin2)

    #Normalize the normal vector
    normal_vector /= np.linalg.norm(normal_vector)

    #Isocenter in scanner coordinate system (in scanner coordinates, this is the origin, (0,0,0)) <- THIS IS AN ASSUMPTION
    isocenter_pos = np.array([0, 0, 0])  

    #Project the isocenter position onto the slice normal axis
    z_isocenter = np.dot(isocenter_pos - slice_origin1, normal_vector) #isocenter_pos - slice_origin1 is the vector between these two points
    print("Z-Isocenter position along rotated slice axis, relative to the origin of slice 1:", z_isocenter)

    #Distance of the rotated slice 1 to the isocenter through projection
    rotated_slice_position1 = np.dot(slice_origin1, normal_vector) 
    print("Z-position of the first rotated slice from projected isocenter:", rotated_slice_position1)

    #Distance of the rotated slice 2 to the isocenter through projection
    rotated_slice_position2 = np.dot(slice_origin2, normal_vector) 
    print("Z-position of the second rotated slice from projected isocenter:", rotated_slice_position2)

    distance_between_slices = np.abs(rotated_slice_position2-rotated_slice_position1)
    print("Distance between slice centers along normal axis:", str(distance_between_slices))
    
    #Get the slice thickness 
    slice_thickness = slice_thickness 
    print('slice thickness: ', str(slice_thickness))

    #Set the distance factor (How can I read this from the headers?)
    dist_factor = (distance_between_slices-slice_thickness)/slice_thickness*100 #0 if contiguous
    print('distance factor: ', str(dist_factor))

    slice_gap = slice_thickness + slice_thickness*dist_factor/100 #The distance between two slice centers in mm
    print('slice gap: ', str(slice_gap))

    dist_from_slice_1_normalized = rotated_slice_position1/slice_gap
    print('dist_from_slice_1_normalized: ' + str(dist_from_slice_1_normalized))

    isocenter = 1 - dist_from_slice_1_normalized
    print('isocenter: ' + str(isocenter), ' (where slice 1 is at 1 and slice 2 is at 2)')

    #----Run preprocessing for prospective data----
    inputs = preproc(kspace=kspace[:num_timeframes_2_use,...], traj=trajectory_from_scanner, dens=dens, 
                     image_shape=image_shape_from_scanner, accfactor=accfactor, architecture=architecture, 
                     multicoil=multicoil, multiphase=multiphase, number_of_coils=number_of_coils, 
                     only_undersample=only_undersample, complex_input_output=complex_input_output, 
                     num_simu_SMS_slices=num_simu_SMS_slices, interleaves=interleaves, prospective=prospective, 
                     num_timeframes_2_use=num_timeframes_2_use, alternate=alternate, isocenter=isocenter, 
                     return_kspace=return_kspace, parity=parity)
    
    #----Run inference and save animations----
    inputs = inputs[0]
    inputs = inputs[:, :num_timeframes_2_use, ...]

    pred = np.zeros_like(inputs)
    if not complex_input_output[1]:
        pred = pred[..., 0]
        pred = tf.Variable(tf.expand_dims(pred, -1))
    for i in range(0,inputs.shape[0]):
        #Apply the normalization separately to each 0th dimension
        if complex_input_output[0]:
            input_nrmlz = inputs[i,...]
        else:
            input_nrmlz = nrmlz(inputs[i,...])
        input_nrmlz = tf.expand_dims(input_nrmlz, axis=0)
        print(tf.reduce_max(input_nrmlz))
        print(tf.reduce_min(input_nrmlz))
        result_temp = model.predict(input_nrmlz)
        pred[i, ...].assign(result_temp)

    #Normalize the predicted slices separately between slices
    pred_normalized = tf.TensorArray(dtype=pred.dtype, size=pred.shape[0])
    for slice in range(0,pred.shape[0]):
        normalized_slice = nrmlz(pred[slice, ...])
        pred_normalized.write(slice,normalized_slice)
    pred = pred_normalized.stack()

    #Check shapes and squeeze
    print('Input shape: ' + str(np.shape(inputs)))
    print('Pred shape: ' + str(np.shape(pred)))

    #Create animation
    animation = plot_video(pred,inputs, [], complex_input_output, 'ML', slice_indices)
