#####################################################################################
# Generalised Imports (Define Imports within this Section)
#####################################################################################

import numpy 

#####################################################################################

#####################################################################################
# Generalised Functions (Functions that are used across several Tasks defined here):
#####################################################################################

def ExampleGeneralFunction(): return None

#####################################################################################




#####################################################################################
# TASK 1: Mathematical Derivation & Operator Splitting
#####################################################################################
# Assigned to: Junayd. K
#####################################################################################

def strang_split_step(psi, V, K2, dt, hbar = 1.0, m = 1.0, kinetic_step = None): 

#####################################################################################

    """

    Advance psi by one time step dt using Strang operator splitting.

    The exact evolution is psi(t + dt) = exp(-i H dt / hbar) * psi(t), H = T + V
    T and V do not commute, so we approximate:

        exp(-i H dt / hbar) = exp(-i V / 2hbar) * exp(-i T dt / hbar) * exp(-i V dt / 2hbar)

    This has errors O(dt^3) per step (O(dt^2) overall)

    V is diagonal in position space -> multiply by phase
    T is diagonal in momentum space -> multiply by phase in Fourier space
    convert between position and momentum space using FFTs
    every factor is unitary, so the norm of psi is preserved

    Parameters
    -----------

    psi : 2D complex array - the wavefunction itself
    V   : 2D real array - potential on the same (x, y) grid as psi
    K2  : 2D real array, kx^2 + ky^2 on the FFT momentum grid
    dt  : time step
    kinetic_step : optional function f(psi, dt) -> psi
    """
    half_V = numpy.exp(-1j * V * dt / (2 * hbar))

    # Apply the potential energy operator (the first V/2 step) for half a time step

    psi = half_V * psi

    # Apply the kinetic energy operator (the T step [momentum-space step]) for a full time step, either using the default FFT method or a function taken from Task 3
    
    if kinetic_step == None:
        # for clarity on this step, note that T = p^2 / (2 m) = hbar^2 k^2 / (2 m), so the kinetic energy operator is exp(-i T dt / hbar) = exp(-i hbar k^2 dt / (2 m))
        kin = numpy.exp(-1j * hbar * K2 * dt / (2 * m))
        psi = numpy.fft.ifft2(kin * numpy.fft.fft2(psi))
    else:
        psi = kinetic_step(psi, dt)

    # Apply the potential energy operator (the second V/2 step) for half a time step    

    psi = half_V * psi
    
    return psi
    



#####################################################################################
# TASK 2: 2D Spatial Grid & Wave Packet Initialization
#####################################################################################
# Assigned to: Zara. I
#####################################################################################

def ReasonableFunctionNameForTask2(): return None

#####################################################################################





#####################################################################################
# TASK 3: Momentum Space Kinetic Propagation
#####################################################################################
# Assigned to: Mohamed Malik, Abdur.M
#####################################################################################

def kinetic_propagation_step(psi, dx, dy, dt, mass=1.0, hbar=1.0):
    """Advance psi by one kinetic step of the split-step Fourier method.

    In momentum space the kinetic operator is diagonal (T = hbar^2 k^2 / 2m),
    so the exact step is a phase exp(-i*hbar*k^2*dt / 2m) applied to each (kx, ky).
    
    Parameters:
    
    psi : 2D complex numpy array, shape (ny, nx)
        Wavefunction on a uniform grid, indexed psi[y, x] (rows = y, columns = x).
    dx, dy : float
        Grid spacing in the x and y directions.
    dt : float
        Time step for the propagation.
    mass : float, optional
        Particle mass (default 1.0, natural units).
    hbar : float, optional
        Reduced Planck constant (default 1.0, natural units).
    """
    ny, nx = psi.shape  # arrays are indexed psi[y, x]: rows = y, columns = x

    # fftfreq gives cycles per unit length; multiply by 2*pi for angular wavenumber k.
    # Its ordering matches fft2's output, so no fftshift is needed.
    kx = 2 * np.pi * fft.fftfreq(nx, d=dx)
    ky = 2 * np.pi * fft.fftfreq(ny, d=dy)
    k2 = kx[np.newaxis, :] ** 2 + ky[:, np.newaxis] ** 2  # shape (ny, nx)

    # |phase| = 1 everywhere, so this step conserves the norm of psi
    phase = np.exp(-1j * hbar * k2 * dt / (2 * mass))

    psi_k = fft.fft2(psi, workers=-1)            # real space -> momentum space
    return fft.ifft2(phase * psi_k, workers=-1)  # apply phase -> back to real space

#####################################################################################

#####################################################################################
# TASK 4: Modular Potential Energy Framework
#####################################################################################
# Assigned to: Carlton.C
#####################################################################################

def ReasonableFunctionNameForTask4(): return None

#####################################################################################
