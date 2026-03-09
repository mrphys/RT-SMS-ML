#!/usr/bin/env python
# coding: utf-8

#Code for training an artifact suppression network for spiral SMS artifacts. 
#Author: Dr. Julius Åkesson 

#Imports
import os
import numpy as np
import tensorflow as tf
import tensorflow_mri as tfmri
import random
import matplotlib.pyplot as plt
import datetime
import tqdm
import glob
import h5py
import gc
import numpy as np
import matplotlib.animation as ani
from IPython.display import display
from IPython.display import HTML
from utils.preproc import preproc #Import the preprocessing function from an external .py file

#Device settings
os.environ['CUDA_VISIBLE_DEVICES'] = '0' 
try:
    physical_devices = tf.config.experimental.list_physical_devices('GPU')
    tf.config.experimental.set_memory_growth(physical_devices[0], True)
except:
    print('Running on CPU')

#-----------------------SET CONFIG----------------------
#Seed configuration
seed_value=1337
random.seed(seed_value)
np.random.seed(seed_value)
tf.random.set_seed(seed_value)

#General config
DEBUG = False 
RUN_PREPROCESSING = True 
load_dir_datetime_data = "" #If RUN_PREPROCESSING is False, add the time string of processed data here (e.g. 20270101_010229)
recommence_training = False
recommence_training_path = '' #Path to read the weights from in order to recommence an already started training
timestr = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

#Data preprocessing config
only_undersample = False #For testing the network with only undersampling and no SMS
interleaves = 24 #Number of interleaves of the full trajectory to use in training data
num_timeframes_2_use = 24 #Number of timeframes to use in training data
accfactor = 2 #Acceleration factor
number_of_coils = 10 #Number of coils to use in training data
isocenter = 1.5 #Isocenter (1: centre of slice 1, 2: centre of slice 2)
num_simu_SMS_slices = 1 #Number of simultaneously processed SMS slices  
num_per_subject = 1 #Number of training samples (SMS pairs) to collect from each subject 
parity = 0 #Determines the order of phase values in the simulated blip pattern 
multicoil = True #Use multicoil data for training 
multiphase = True #Use multiphase data for training
complex_input_output = [True,False] #Stacks real and imaginary parts along the channel dimension (First element: Input, Second element: Output)
alternate = False #Alternate blip signs between timeframes to achieve greater temporal difference in artifacts
prospective = False
return_kspace = False

#Model config
architecture = '3DUNet' #This is currently the only available option
pool_size = [1, 2, 2] 
filters = [64,92,128]

#Training config
learning_rate=0.0001 
batch_size = 1
epochs = 100
experiment_name= 'my_model' 
data_folder = 'prepared_data_npz' 
if DEBUG:
    epochs = 10
else:
    epochs = epochs
#-----------------------END OF CONFIG SETTING----------------------

#--------------------------FUNCTION DEFINITIONS---------------------------
def load_kspace_data(foldername):
    """Loads the saved k-space data from a file.
 
    Parameters:
    - foldername: The path to the k-space data (tensor).
    
    Returns:
    - kspace_tensor: The loaded k-space data as a TensorFlow tensor.
     """
    
    #Convert Tensor to a string if necessary 
    if isinstance(foldername, tf.Tensor):
        foldername = tf.get_static_value(foldername)  #Try extracting static value
        if foldername is None:  #Use tf.py_function instead
            foldername = tf.py_function(lambda x: x.numpy().decode("utf-8"), [foldername], tf.string)

    #Ensure foldername is a regular string, not bytes
    if isinstance(foldername, bytes):
        foldername = foldername.decode("utf-8")  #Convert from bytes to string

    #Load the k-space tensor
    dataset = np.load(foldername)
    kspace_np = dataset['kspace']  #Read numpy array
    kspace_tensor = tf.convert_to_tensor(kspace_np, dtype=tf.complex64)

    gc.collect()
    return kspace_tensor
  
def data_generator(dataset='', datasplitname='', trajectory_from_scanner='', dens='', image_shape_from_scanner='', 
                   accfactor='', architecture='', multicoil='', multiphase='', number_of_coils='', 
                   only_undersample='', complex_input_output='', num_simu_SMS_slices='', interleaves='', 
                   prospective='', num_timeframes_2_use='', num_per_subject='', alternate='', 
                   isocenter='', return_kspace=''):
    """Data generator that generates pre-processed data
        
        Parameters:
        - dataset: The input dataset containing all data elements to be preprocessed (as filenames) 
        - datasplitname: Name of the current datasplit (e.g. 'train') 
        - trajectory_from_scanner: The spiral trajectory for preprocessing.
        - dens: The density compensation weights. 
        - image_shape_from_scanner: The image shape.           
        - accfactor: The acceleration factor (e.g. 2 for SMS-2). 
        - architecture: String stating the choice of architecture (currently only supports '3DUNet') 
        - multicoil: Boolean stating if we want to use multicoil data for training.
        - multiphase: Boolean stating if we want to use multiphase data for training.
        - number_of_coils: The number of coils to use for training. 
        - only_undersample: Boolean staing if we want to test the network with only in-plane undersampling and no SMS. 
        - complex_input_output: Boolean list stating if input and output should be complex (First element: Input, Second element: Output). 
        - num_simu_SMS_slices: Number of simultaneously processed SMS slices.
        - interleaves: Number of interleaves of the full trajectory to use. 
        - prospective: Boolean stating if the current dataset is a prospective dataset or not.  
        - num_timeframes_2_use: Number of timeframes to be used. 
        - num_per_subject: Number of image pairs to collect per subject.
        - alternate: Boolean stating if we want the simulated blip pattern to alternate in sign between timeframes or not. 
        - isocenter: The position of the isocenter relative to two SMS-2 slices (1: centre of slice 1, 2: centre of slice 2).
        - return_kspace: Boolean indicating if the function should return the processed k-space instead of image tensors.
    
        Yields:
        - input_subelement: The input data as a TensorFlow Dataset
        - output_subelement: The ground truth data as a TensorFlow Dataset
    """
    datacount = 1
    for data in dataset:
        print('Processing ' + datasplitname + ' dataset number: ' + str(datacount))
        datacount += 1
        foldername = data

        #Convert the folder name to a string
        if isinstance(foldername, tf.Tensor):
            foldername = tf.get_static_value(foldername)  #Try extracting static value
        if foldername is None:  # If not possible to extract, use tf.py_function
            foldername = tf.py_function(lambda x: x.numpy().decode("utf-8"), [foldername], tf.string)
        if isinstance(foldername, bytes): # Ensure foldername is a regular string, not bytes
            foldername = foldername.decode("utf-8")  # Convert from bytes to string

        #Load the slices in the folder
        slices = [os.path.join(foldername, fname) for fname in tf.io.gfile.listdir(foldername)]
        numslices = tf.size(slices)

        #Generate groups for sampling the slice pairs
        indices_2_use = generate_unique_and_overlapping_groups(numslices, group_size=accfactor, min_gap=2, max_gap=6, seed=1337)

        for i in range(0, num_per_subject):
            slice_indices = indices_2_use[i]
            print("current slice indices: ", slice_indices)
            
            kspace0 = load_kspace_data(slices[slice_indices[0]])
            kspace1 = load_kspace_data(slices[slice_indices[1]])
            kspace = tf.concat([kspace0, kspace1], axis=1)
            del kspace0, kspace1
            gc.collect()
            
            if tf.shape(kspace)[1] > 1: #Make sure we have more than one timeframe, otherwise it won't work
                input_data, output_data = preproc(kspace=kspace, traj=trajectory_from_scanner, dens=dens, image_shape=image_shape_from_scanner, 
                                                  accfactor=accfactor, architecture=architecture, multicoil=multicoil, multiphase=multiphase, 
                                                  number_of_coils=number_of_coils, only_undersample=only_undersample, 
                                                  complex_input_output=complex_input_output, num_simu_SMS_slices=num_simu_SMS_slices, 
                                                  interleaves=interleaves, prospective=prospective, num_timeframes_2_use=num_timeframes_2_use, 
                                                  alternate=alternate,isocenter=isocenter, return_kspace=return_kspace, parity=parity)

                input_data_split, output_data_split = split_elements(input_data, output_data)

                del input_data, output_data
                gc.collect()
                
                #Yield split elements
                for input_subelement, output_subelement in zip(input_data_split, output_data_split):
                    yield input_subelement, output_subelement
            else:
                print('Skipped file number ' + str(datacount) + 'due to incompatible data shape')
            del kspace
            gc.collect()

def generate_unique_and_overlapping_groups(tensor_length, group_size=2, min_gap=2, max_gap=6, seed=None):
    """Randomly generates image pairs (groups) prioritizing those with unique entries.

    Parameters:
    - tensor_length (int): Total length of the tensor.
    - group_size (int): Number of elements in each group (e.g., 2 for pairs, 3 for triplets).
    - min_gap (int): Minimum gap between consecutive elements in the group.
    - max_gap (int): Maximum gap between consecutive elements in the group.
    - seed (int, optional): Seed for reproducibility.

    Returns:
    - groups: Tuple list of all possible groups.
    """
    if seed is not None:
        np.random.seed(seed)

    all_groups = set()

    #Generate all possible valid groups
    for start in range(tensor_length):
        group = [start]

        def generate_group(current_group, current_index):
            if len(current_group) == group_size:
                all_groups.add(tuple(current_group))
                return
            
            for gap in range(min_gap, max_gap + 1):
                next_index = current_index + gap
                if next_index < tensor_length:
                    generate_group(current_group + [next_index], next_index)

        generate_group(group, start)

    #Convert to list and shuffle for randomness
    all_groups = list(all_groups)
    np.random.shuffle(all_groups)

    #Separate unique and overlapping groups
    unique_groups = []
    overlapping_groups = []
    used_indices = set()

    for group in all_groups:
        if all(idx not in used_indices for idx in group):
            unique_groups.append(group)
            used_indices.update(group)
        else:
            overlapping_groups.append(group)

    # Concatenate unique and overlapping groups
    return unique_groups + overlapping_groups

def nrmlz(im):
    """Z-score normalization function for images.

    Parameters:
    - im: The input image tensor.
    
    Returns:
    - The normalized input image tensor.
    """
    return (im - tf.math.reduce_min(im))/(tf.math.reduce_max(im) - tf.math.reduce_min(im)) #Max-min-normalization

def plotVid(tensor):
    """Function for generating an animation from an input tensor of shape [time, rows, cols].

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

    # Create an initial image
    im = ax.imshow(frames[0], cmap='gray', vmin=0, vmax=255)
    ax.axis('off')

    def updatefig(frame):
        im.set_array(frames[frame])
        return [im]

    animation = ani.FuncAnimation(fig, updatefig, frames=num_frames, 
    interval=100,  # Interval between frames in milliseconds
    blit=True)
    plt.tight_layout(pad=0.0, w_pad=0.0, h_pad=0.0) 
    return animation

def plot_video(image,zfill,pred,complex_input_output):
    """Function for creating and returning an animation to be saved as a gif. 

    Parameters:
    - image: the ground truth image.
    - zfill: The zero-filled image with that is given as input to the model.
    - pred: The predicted image given by the model.
    - complex_input_output: Booleans for determining if input and output are complex.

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
        zfill_disp = tfmri.coils.combine_coils(zfill[slice,...], coil_axis=-1) #Change this if you want a single coil instead:   #
        if tf.size(tf.constant(pred)) == 0:
            catinhat= np.concatenate((nrmlz(zfill_disp), nrmlz(image_disp)), axis = 1)
        else:
            pred_disp = pred[slice,:,:,:,0]
            catinhat= np.concatenate((nrmlz(zfill_disp), nrmlz(pred_disp), nrmlz(image_disp)), axis = 1)
        animation = plotVid(catinhat)
    return animation

def has_no_nans(features, labels):
    """Function for determining if the input features contain any NaN:s."""
    features_has_nans = tf.reduce_any(tf.math.is_nan(features))
    labels_has_nans = tf.reduce_any(tf.math.is_nan(labels))
    return tf.logical_not(features_has_nans) and tf.logical_not(labels_has_nans)

def filter_nans(dataset):
    """Function for filtering away the NaN:s."""
    dataset_filtered = dataset.filter(has_no_nans)
    return dataset_filtered

def normalize_individual_slices_wrapper(input, target):
    """Wrapper function for normalizing individual slices."""
    return normalize_individual_slices(input, target, complex_input_output)

def normalize_individual_slices(input, target, complex_input_output):
    """Function for normalizing individual slices."""
    if not complex_input_output[0]:
        input = nrmlz(input)    
    if not complex_input_output[1]:
        target = nrmlz(target)
    return (input, target)

def split_elements(input_data, output_data):
    """Function for splitting joint input and output images into separate elements."""
    input_data_split = tf.unstack(input_data, axis=0)
    output_data_split = tf.unstack(output_data, axis=0)
    print(tf.shape(input_data_split))
    print(tf.shape(output_data_split))
    return input_data_split, output_data_split

#Main method
if __name__ == "__main__": 
    
    #------------------------------------------------
    #Read the prospective example dataset from file
    with h5py.File("prospective_example.h5", "r") as f:
        #Data 
        kspace = f["data/kspace"][:]
        trajectory_from_scanner = f["data/trajectory"][:]

        #Config 
        image_shape_from_scanner = f["config/image_shape_from_scanner"][:]
    #------------------------------------------------

    #Compute density compensation weights
    dens = tfmri.sampling.estimate_density(tf.expand_dims(tf.expand_dims(trajectory_from_scanner[0, :, 0, :], axis=0), 
                                                          axis=0), image_shape_from_scanner,method="pipe")

    #Set training parameters and model configurations
    combined_loss = tfmri.losses.StructuralSimilarityLoss(rank=2) #Rank: The number of spatial dimensions. Must be 2 or 3.

    config={'experiment_path': 'training',
        'experiment_name': experiment_name,
        'data_folder': data_folder, #Folder containing the data
        'split' : [0.75,0.10,0.15], #train, val, test
        'split_mode': 'noshuffle', #noshuffle or random
        'learning_rate': learning_rate,
        'optimizer': tf.keras.optimizers.Adam(learning_rate=learning_rate,clipnorm=1),
        'epochs':epochs,
        'loss': combined_loss,
        'metrics':[tfmri.metrics.PeakSignalToNoiseRatio(rank=2),
                tfmri.metrics.StructuralSimilarity(rank=2)]}

    #Model-specific configurations
    config_model={'filters': filters, 
        'block_depth': 2,
        'kernel_size': 3,
        'activation': lambda x:tf.keras.activations.relu(x,alpha=0.1),
        'out_channels': accfactor,
        'out_activation': 'linear',
        'kernel_initializer': tf.keras.initializers.HeUniform(seed=1)}

    #Read training files and split data
    train_files=[]
    val_files=[]
    test_files=[]
    file_order=[]
    filelist=[]

    #Fill the list of filenames
    path_extension_data=os.path.join(config['data_folder'], '*/')
    for file in tqdm.tqdm(glob.glob(path_extension_data)):
        filelist.append(file)
    numfiles = 10 if DEBUG else len(filelist)
    filelist = filelist[0:numfiles]
    print('Number of files used: ' + str(np.shape(filelist))) #Print the number of files in the filelist

    #Split the files into training, test, and validation
    if config['split_mode'] == 'random':
        sorted_files =random.shuffle(filelist) 
    else:
        sorted_files = [x for x in sorted(filelist)]   
    inhouse_files = sorted_files #Make sure that the test/val sets only contain in-house files
    n=len(inhouse_files)

    #Perform splitting
    ntrain=int(config['split'][0]*n)
    nval=int(config['split'][1]*n)
    ntest=int(np.ceil(config['split'][2]*n))
    train_files.append(inhouse_files[:ntrain])
    val_files.append(inhouse_files[ntrain:ntrain+nval])
    test_files.append(inhouse_files[ntrain+nval:ntrain+nval+ntest])
    train_files=np.concatenate(train_files,axis=0)
    val_files=np.concatenate(val_files,axis=0)
    test_files=np.concatenate(test_files,axis=0)

    #Shuffle files
    random.shuffle(train_files)
    random.shuffle(val_files)
    random.shuffle(test_files)

    #Print the number of files in each split
    print('Total/Train/Val/Test:',len(train_files)+len(val_files)+len(test_files),
      '/',len(train_files),'/',len(val_files),'/',len(test_files),'leftovers:',n-ntrain-nval-ntest)

    #Test the preprocessing function
    input_shape = tf.TensorShape([num_timeframes_2_use, int(240), int(240), 20]) 
    output_shape = tf.TensorShape([num_timeframes_2_use, int(240), int(240), 1]) 
    gc.collect()

    #Generate and cache a TensorFlow dataset with training, validation and test data 
    if RUN_PREPROCESSING:
        dataset_dir = 'dataset/data_cache_' + timestr
    else:
        dataset_dir = 'dataset/data_cache_'+ load_dir_datetime_data
    cache_folder = dataset_dir + '/train/'  
    cache_folder_val = dataset_dir + '/val/' 
    cache_folder_test = dataset_dir + '/test/'

    #Create new directories
    if RUN_PREPROCESSING:
        os.makedirs(dataset_dir,exist_ok=True)
        os.makedirs(cache_folder,exist_ok=True) 
        os.makedirs(cache_folder_val,exist_ok=True)
        os.makedirs(cache_folder_test,exist_ok=True)

    datasets=[train_files,val_files,test_files]
    dataset_withtransforms=[]
    if RUN_PREPROCESSING:
        for datasplit,dataset in enumerate(datasets):
            if datasplit == 0:
                datasplitname = 'train'
            elif datasplit == 1:
                datasplitname = 'val'
            elif datasplit == 2:
                datasplitname = 'test'
            dataset = tf.data.Dataset.from_tensor_slices(tf.convert_to_tensor(list(map(str, dataset)), dtype=tf.string))                    

            # Create a dataset using from_generator() and prefetch it
            processed_dataset = tf.data.Dataset.from_generator( 
                    lambda: data_generator(dataset=dataset, datasplitname=datasplitname, trajectory_from_scanner=trajectory_from_scanner,
                                           dens=dens, image_shape_from_scanner=image_shape_from_scanner, accfactor=accfactor, 
                                           architecture=architecture, multicoil=multicoil, multiphase=multiphase, 
                                           number_of_coils=number_of_coils, only_undersample=only_undersample, 
                                           complex_input_output=complex_input_output, num_simu_SMS_slices=num_simu_SMS_slices, 
                                           interleaves=interleaves, prospective=prospective, num_timeframes_2_use=num_timeframes_2_use, 
                                           num_per_subject=num_per_subject, alternate=alternate, isocenter=isocenter, 
                                           return_kspace=return_kspace),
                    output_signature=(tf.TensorSpec(shape=input_shape, dtype=tf.float32), tf.TensorSpec(shape=output_shape, dtype=tf.float32)))

            if datasplit==0: #If training data
                processed_dataset = processed_dataset.cache(os.path.join(cache_folder, 'cache_train.tfrecord')) 
                processed_dataset.save(cache_folder)

            processed_dataset=processed_dataset.shuffle(buffer_size=4,seed=1, reshuffle_each_iteration=True) #Note, caching after shuffling causes the same data to be used each epoch, so don't do it for training data
            if datasplit==1: #If validation data
                processed_dataset = processed_dataset.cache(os.path.join(cache_folder_val, 'cache_val.tfrecord')) 
                processed_dataset.save(cache_folder_val)
            elif datasplit==2: #If test data
                processed_dataset = processed_dataset.cache(os.path.join(cache_folder_test, 'cache_test.tfrecord')) 
                processed_dataset.save(cache_folder_test)
            if (num_simu_SMS_slices == 1): #If the slices are being input separately, we need to re-normalize individual slices before batching
                processed_dataset = processed_dataset.map(normalize_individual_slices_wrapper)
            prefetched_dataset = processed_dataset
            for processed_data in prefetched_dataset:
                input_shape = processed_data[0].shape
                output_shape = processed_data[1].shape
                print(input_shape)  #Print or inspect the processed data, also saving the input shape for defining the model
                print(output_shape)  #Print or inspect the processed data, also saving the input shape for defining the model
            dataset_withtransforms.append(processed_dataset)
    else: #If we are loading already processed data 
        for datasplit,dataset in enumerate(datasets):
            if datasplit==0: #If training data
                dataset=tf.data.Dataset.load(cache_folder)
                dataset=dataset.shuffle(buffer_size=4,seed=1, reshuffle_each_iteration=True) 
            elif datasplit==1: #If validation data
                dataset=tf.data.Dataset.load(cache_folder_val)
            elif datasplit==2: #If test data
                dataset=tf.data.Dataset.load(cache_folder_test)
            if (num_simu_SMS_slices == 1): #If the slices are being input separately, we need to re-normalize individual slices before batching
                dataset = dataset.map(normalize_individual_slices_wrapper)
            for processed_data in dataset:
                input_shape = processed_data[0].shape
                output_shape = processed_data[1].shape
                print(input_shape)  #Print or inspect the processed data, also saving the input shape for defining the model
                print(output_shape)  #Print or inspect the processed data, also saving the input shape for defining the model
            dataset_withtransforms.append(dataset)

    #Filter away samples with NaNs
    dataset_withtransforms[0] = filter_nans(dataset_withtransforms[0])
    dataset_withtransforms[1] = filter_nans(dataset_withtransforms[1])
    dataset_withtransforms[2] = filter_nans(dataset_withtransforms[2])

    #Perform batching 
    dataset_withtransforms[0]=dataset_withtransforms[0].batch(batch_size,drop_remainder=True) #Set the batch size for the training set
    dataset_withtransforms[0]=dataset_withtransforms[0].prefetch(4)
    dataset_withtransforms[1]=dataset_withtransforms[1].batch(1,drop_remainder=False) #Set the batch size for the validation set
    dataset_withtransforms[1]=dataset_withtransforms[1].prefetch(4)
    dataset_withtransforms[2]=dataset_withtransforms[2].batch(1,drop_remainder=False) #Set the batch size for the test set

    #Define and compile Model
    path = config['experiment_path']
    exp_name = os.path.splitext(os.path.basename(config['experiment_name']))[0]
    exp_name += '_' + timestr
    exp_dir = os.path.join(path, exp_name)
    os.makedirs(exp_dir,exist_ok=True)
    image_inputs= tf.keras.Input(input_shape) #tf.keras.backend.image_data_format() is channels_last -> BHWDC 
    if complex_input_output[1]: #If complex output
            config_model['out_channels']= 2 #Real and imaginary
    else:
            config_model['out_channels']= 1
    config_model['pool_size'] = pool_size 
    config['loss'] = combined_loss 
    outputs=tfmri.models.UNet3D(**config_model)(image_inputs)
    model=tf.keras.Model(inputs=image_inputs,outputs=outputs)                    
    model.compile(optimizer=config['optimizer'],
                    loss=config['loss'],
                    metrics=config['metrics'] or None,
                    run_eagerly=False)
    
    #Summarize model and define callbacks
    model.summary()
    callbacks=[]
    checkpoint_filepath=os.path.join(exp_dir,'ckpt/saved_model')
    os.makedirs(checkpoint_filepath,exist_ok=True)
    print(checkpoint_filepath)
    callbacks.append(tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_filepath,
            monitor='val_loss',
            mode='min',
            save_weights_only=False,
            save_best_only=True))

    #Train the model
    tf.config.run_functions_eagerly(True)
    if recommence_training:
        model.load_weights(recommence_training_path)

    history=model.fit(dataset_withtransforms[0],
            epochs=config['epochs'],
            verbose=1,
            callbacks=callbacks,
            validation_data=dataset_withtransforms[1])
    with h5py.File(checkpoint_filepath + '/training_history.h5', 'w') as h5_file:
        for key, value in history.history.items():
            h5_file.create_dataset(key, data=value)

    #Display the test set images (and save to the "test_set_images" folder)
    test_input = dataset_withtransforms[2] 
    num = 0
    test_set_ims_dir = 'test_set_images'
    os.makedirs(test_set_ims_dir,exist_ok=True)
    for input, target in test_input:
        #Run inference
        pred = model.predict(input)

        #Check shapes and squeeze
        print('Input shape: ' + str(np.shape(input)))
        print('Pred shape: ' + str(np.shape(pred)))
        print('Target shape: ' + str(np.shape(target)))

        animation = plot_video(target, input ,pred, complex_input_output)
        filename = os.path.join(test_set_ims_dir, 'tsim' + str(num) + '.gif')
        animation.save(filename)
        num = num + 1

    #Evaluate and print model performance on test set    
    test_results = model.evaluate(test_input)
    print("Test set results:")
    for name, value in zip(model.metrics_names, test_results):
        print(f"  {name}: {value:.4f}")
