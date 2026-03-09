#Imports
from numpy import pi
import tensorflow as tf
import numpy as np

def off_centre_correction(image_shape, FOV, sPosition_dSag, sPosition_dCor, sPosition_dTra, 
                          sNormal_dSag, sNormal_dCor, sNormal_dTra, sliceacc, traj, data, slicepos):
    dx = FOV/image_shape[0]
    dy = FOV/image_shape[1]
    
    maxkx = maxky = np.pi

    #Slice origin for slice 0 in the scanner coordinate system
    dSag = sPosition_dSag[slicepos] 
    dCor = sPosition_dCor[slicepos] 
    dTra = sPosition_dTra[slicepos] 

    #Transform the scanner coordinate system arrays to rotated coordinate system arrays based on the normal vector
    #-----------------------------------------------------------------------------------------------------------------------------
    slice_origin = np.array([dSag, dCor, dTra]) #Slice origin in the scanner coordinate system
    print("slice origin:", slice_origin)

    #Get the normal vector for slice 0
    dNormal = { 
        'dSag': sNormal_dSag[slicepos], 
        'dCor': sNormal_dCor[slicepos], 
        'dTra': sNormal_dTra[slicepos], 
    }
    normal_vector = np.array([dNormal['dSag'], dNormal['dCor'], dNormal['dTra']])
    print("normal_vector:", normal_vector)
    normal_vector /= np.linalg.norm(normal_vector) #Normalize the normal vector

    #Compute the projection of the slice origin onto the normal vector
    slice_origin_projection = np.dot(slice_origin, normal_vector) * normal_vector
    print("slice origin projection:", slice_origin_projection)

    #Compute the distances in the rotated coordinate system
    slice_origin_new = slice_origin - slice_origin_projection
    if normal_vector[0] < 0: #If the sagittal component of the normal vector is negative
        dSag_projected = slice_origin_new[0]
    else: #If the sagittal component of the normal vector is positive
        dSag_projected = -slice_origin_new[0]
    dCor_projected = slice_origin_new[1] 
    print("projected slice origin:", slice_origin_new)
    #-----------------------------------------------------------------------------------------------------------------------------
        
    Dx = dSag_projected/dx/2 
    Dy = dCor_projected/dy/2 
    
    #Phase-roll in k-space.
    data = data[:, :, :,:traj.shape[1], :]
    phaseRoll = tf.math.exp(1j * tf.cast((- traj[...,-1]/maxkx)*2*np.pi*Dx - (traj[...,-2]/maxky)*2*np.pi*Dy, dtype=tf.complex64))
    phaseRoll = tf.expand_dims(tf.expand_dims(phaseRoll, axis=1), axis=1)
    phaseRoll = tf.tile(phaseRoll, [1, 1, data.shape[2], 1, 1]) 
    return data * phaseRoll