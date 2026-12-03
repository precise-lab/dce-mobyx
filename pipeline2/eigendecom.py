import h5py 
import numpy as np
import matplotlib.pyplot as plt
import glob
import cupy as cp

if __name__=="__main__":
    nvoxels = 248*248*200
    nframes = 12*60*20
    n_resp_phases = 50
    n_repetitions = 4
    nframes_per_phase = nframes // n_resp_phases
    n_frames_local = nframes_per_phase//n_repetitions
    print(f"{nframes} {n_resp_phases} {nframes_per_phase} {n_frames_local}")
    
    A = cp.zeros((nframes_per_phase,nframes_per_phase), dtype=np.float32)
    for resp_phase in np.arange(n_resp_phases):
        p0 = cp.empty((nvoxels, nframes_per_phase), dtype=np.float32)
        for rep in np.arange(n_repetitions):
            index = rep * n_resp_phases + resp_phase
            fname = f"p0/p0_{index:05d}.h5"
            print(fname)
            with h5py.File(fname, "r") as fid:
                p0[:, rep:nframes_per_phase:n_repetitions] = cp.array(fid["p0"][:,:,:,:n_frames_local]).reshape(-1, n_frames_local)
        
        A = A + (p0.T @ p0)

    A_cpu = cp.asnumpy(A)
    [U, S, Uh] = np.linalg.svd(A_cpu) 

    plt.figure()
    plt.semilogy(np.sqrt(S), 'o')
    plt.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.savefig("Singular_values_sim_factorization.png")

    plt.figure()
    cumS = np.cumsum(S)
    plt.plot(cumS / cumS[-1], 'o')
    plt.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.7)
    plt.savefig("Cum_sum_explained.png")

    plt.figure()
    plt.plot(U[:,0], label='sigma[0]')
    plt.plot(U[:,1], label='sigma[1]')
    plt.plot(U[:,2], label='sigma[2]')
    plt.plot(U[:,3], label='sigma[3]')
    plt.plot(U[:,4], label='sigma[4]')
    plt.legend()
    plt.savefig("evects.png")

    np.savez('data.npz', U=U, s=S)

    index = np.searchsorted(cumS / cumS[-1], 0.99, side='right')
    print(f"Index {index}; rel_cum_sum: {cumS[index] / cumS[-1]}")
    

