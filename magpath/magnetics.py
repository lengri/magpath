import numpy as np

# ---- constants ----
CONSTANTS = dict(
    qe = 1.602176634e-19,      # elementary charge (C)
    mp = 1.67262192369e-27,    # proton mass (kg)
    c = 299792458.0,           # speed of light (m/s)
    mu0 = 1.25663706127e-6,    # vacuum permeability (H/m)
    Re = 6.37e6,               # Earth radius (m)
    B0 = 3.12e-5,              # equatorial field at surface (T)
)

# ---- Bcart as before (vectorized) ----
def Bcart(x, y, z, alpha_deg=10, mu0=CONSTANTS["mu0"], Re=CONSTANTS["Re"], B0=CONSTANTS["B0"]):
    x, y, z = np.broadcast_arrays(x, y, z)
    R = np.stack((x, y, z), axis=-1)
    norm = np.linalg.norm(R, axis=-1)
    norm = np.where(norm == 0, np.nan, norm)
    Rhat = R / norm[..., None]

    alpha = np.radians(alpha_deg)
    m_mag = (4*np.pi * Re**3 * B0) / mu0
    mvec = m_mag * np.array([np.sin(alpha), 0.0, np.cos(alpha)])  # shape (3,)

    prefactor = mu0 / (4*np.pi * norm**3)
    Rdotm = np.dot(Rhat, mvec)
    B = prefactor[..., None] * (3*Rhat*Rdotm[..., None] - mvec)
    return B  # shape (..., 3)

# ---- helpers to convert initial conditions ----
def spherical_to_cartesian(r, theta, phi):
    """theta = colatitude from +z, phi = azimuth from +x"""
    st = np.sin(theta); ct = np.cos(theta)
    sp = np.sin(phi); cp = np.cos(phi)
    x = r * st * cp
    y = r * st * sp
    z = r * ct
    return np.array([x, y, z], dtype=float)

def make_initial_velocity_toward_center(r_vec, K_eV, pitch_deg=0.0, gyro_phase_deg=0.0):
    """
    Initialize a proton at position r_vec so that it starts moving toward Earth's center (0,0,0).

    Parameters:
    - r_vec: 3-element array, particle position [x,y,z] in meters
    - K_eV: kinetic energy in eV
    - pitch_deg: angle between velocity and radial inward direction (0° = directly toward center)
    - gyro_phase_deg: rotation angle of perpendicular velocity in the plane orthogonal to radial

    Returns:
    - p0: initial momentum vector (kg·m/s)
    - v0: initial velocity vector (m/s)
    """

    # Compute speed from kinetic energy (relativistic)
    K = K_eV * CONSTANTS["qe"]
    gamma = 1.0 + K / (CONSTANTS["mp"] * CONSTANTS["c"]**2)
    v_mag = CONSTANTS["c"] * np.sqrt(1.0 - 1.0 / gamma**2)

    # Radial inward unit vector
    rhat = r_vec / np.linalg.norm(r_vec)
    v_radial = -rhat  # direction toward center

    # Parallel and perpendicular components
    pitch = np.radians(pitch_deg)
    v_par = v_mag * np.cos(pitch)
    v_perp_mag = v_mag * np.sin(pitch)

    # Construct perpendicular basis (any two orthogonal vectors to rhat)
    # Pick arbitrary vector not parallel to rhat
    u = np.array([0.0, 0.0, 1.0])
    if np.allclose(np.abs(np.dot(rhat, u)), 1.0):
        u = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(rhat, u)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(rhat, e1)

    # Perpendicular component using gyro phase
    psi = np.radians(gyro_phase_deg)
    v_perp = v_perp_mag * (np.cos(psi)*e1 + np.sin(psi)*e2)

    # Total velocity
    v0 = v_par * v_radial + v_perp
    p0 = gamma * CONSTANTS["mp"] * v0

    return p0, v0

# ---- relativistic Boris pusher for one particle ----
def boris_push_relativistic(r, p, q, m, dt, Bfunc):
    """
    Advance position r and momentum p by dt using a relativistic Boris push.
    Bfunc should be callable: Bfunc(x,y,z) -> array([Bx,By,Bz])
    Returns updated (r_new, p_new).
    """
    # no electric field, so p_minus = p
    p_minus = p.copy()

    # gamma at p_minus
    pnorm = np.linalg.norm(p_minus)
    gamma = np.sqrt(1.0 + (pnorm/(m*CONSTANTS["c"]))**2)

    # t vector
    B = Bfunc(r[0], r[1], r[2])
    t = (q * dt / (2.0 * m * gamma)) * B
    t2 = np.dot(t, t)

    # p' = p_minus + p_minus x t
    p_prime = p_minus + np.cross(p_minus, t)

    # s = 2*t / (1 + t^2)
    s = 2.0 * t / (1.0 + t2)

    # p_plus = p_minus + p_prime x s
    p_plus = p_minus + np.cross(p_prime, s)

    # after magnetic rotation, p_new = p_plus (no E-field half kicks)
    p_new = p_plus

    # update position using v = p/(gamma m) where gamma corresponds to p_new
    pnorm_new = np.linalg.norm(p_new)
    gamma_new = np.sqrt(1.0 + (pnorm_new/(m*CONSTANTS["c"]))**2)
    v_new = p_new / (gamma_new * m)
    r_new = r + v_new * dt

    return r_new, p_new

# ---- integrate trajectory ----
def integrate_particle(
    r0, 
    p0, 
    q=+CONSTANTS["qe"], 
    m=CONSTANTS["mp"], 
    dt=0.001, 
    nsteps=10000, 
    Bfunc=lambda x,y,z: Bcart(x,y,z), 
    Re=CONSTANTS["Re"]
):
    """
    Integrate single particle trajectory. Returns arrays r_hist (nsteps+1,3) and p_hist (nsteps+1,3)
    dt in seconds. Choose dt small compared to gyroperiod.
    """
    r = r0.copy()
    escape_r = 2*np.linalg.norm(r)
    p = p0.copy()
    r_hist = np.zeros((nsteps+1, 3))
    p_hist = np.zeros((nsteps+1, 3))
    r_hist[0] = r
    p_hist[0] = p
    
    for i in range(nsteps):
        r, p = boris_push_relativistic(r, p, q, m, dt, Bfunc)
        r_hist[i+1] = r
        p_hist[i+1] = p
        
        # optional stop: if particle hits atmosphere (r < Re + h_atm), break
        if np.linalg.norm(r) < Re+1e5:  # particle passes (near) surface
            print("terminate in earth", "min_dist:", np.linalg.norm(r_hist, axis=1).min())
            return r_hist[:i+2], p_hist[:i+2], True  # hit atmosphere
        if np.linalg.norm(r) > escape_r: # particle is far away again
            dists = np.linalg.norm(r_hist, axis=1)
            print("terminate far", "min_dist:", dists[dists>0].min())
            return r_hist[:i+2], p_hist[:i+2], False
    print("terminate max n", "min_dist:", np.linalg.norm(r_hist, axis=1).min())
    return r_hist, p_hist, False

if __name__ == "__main__":
    
    import matplotlib.pyplot as plt
    from palettable.colorbrewer.sequential import Oranges_7 as cmap
    cmap = cmap.mpl_colormap
    import matplotlib.cm as cm
    
    Re = CONSTANTS["Re"]
    mp = CONSTANTS["mp"]
    qe = CONSTANTS["qe"]
    # initial location: 2 Re at equator (theta=90deg), phi=0
    
    n = 1000
    Bstren = np.zeros((n,n))
    x = np.linspace(-4*Re, 4*Re, n)
    z = np.linspace(-4*Re, 4*Re, n)

    X, Z = np.meshgrid(x, z)
    Y = np.zeros_like(X)
    B = Bcart(X, Y, Z)
    Bstren = np.linalg.norm(B, axis=-1)

    dist = np.sqrt(X**2+Y**2)
    # print(dist.min(), dist.max(), )
    max_atm_stren = Bstren[dist>Re].max()

    fg, ax = plt.subplots(1, 1, figsize=(5, 5), layout="constrained")
    n_arrows = 6
    
    im = ax.imshow(
        np.log10(Bstren),
        origin="lower",
        extent=np.array([x.min(), x.max(), z.min(), z.max()])/Re,
        vmax=np.log10(max_atm_stren),
        cmap="gray"
    )

    # Add contour lines (choose a few log10 levels)
    ax.streamplot(X/Re, Z/Re, B[...,0], B[...,2], color="white", density=1, linewidth=0.5)
    ax.add_patch(plt.Circle((0,0), 1, fc='w', ec="black", zorder=100, alpha=0.5))
    
    ev_array = [1e9, 5e9, 1e12]
    theta_array = [15, 150, 270]
    
    norm = plt.Normalize(
        vmin=np.log10(min(ev_array)), 
        vmax=np.log10(max(ev_array))
    )
    
    print(np.log10(min(ev_array)), np.log10(max(ev_array)))
    
    for K_eV in ev_array:
        for theta in theta_array:
            # Loop over multiple trajectories
            # and add the trajectories
            # initial location: 2 Re at equator (theta=90deg), phi=0
            r0 = spherical_to_cartesian(10*Re, np.radians(theta), np.radians(0))
            # initial kinetic energy: 1 GeV proton = 1e9 eV
            
            p0, v0 = make_initial_velocity_toward_center(r0, K_eV, pitch_deg=0, gyro_phase_deg=0.0)
            
            # choose dt: small fraction of gyroperiod. estimate gyrofrequency: omega = qB/(gamma m)
            B_local = Bcart(r0[0], r0[1], r0[2])[0]
            Bmag = np.linalg.norm(B_local)
            dt = 0.001
            #print("B_local (T) =", Bmag, "gamma=", gamma, "gyroperiod(s)=", 2*np.pi/omega)
            r_hist, p_hist, hit = integrate_particle(r0.copy(), p0.copy(), q=+qe, m=mp, dt=dt, nsteps=200000)
            # print("trajectory length:", r_hist.shape[0], "hit atmosphere?", hit)
            
            x_traj = r_hist[:, 0] / Re
            z_traj = r_hist[:, 2] / Re
            ax.plot(x_traj, z_traj, color=cmap(norm(np.log10(K_eV))), lw=1.5)

            # add arrows
            # determine wich ids are in view!
            id_in_view = np.where(
                np.logical_and(
                    np.abs(x_traj)<4,
                    np.abs(z_traj)<4,
                )
            )[0]
            id_arrow = np.linspace(id_in_view.min(), id_in_view.max(), n_arrows)
            id_arrow = [int(id) for id in id_arrow]
            for i in id_arrow:
                dx1_in = x_traj[i]-x_traj[i-1]
                dy1_in = z_traj[i]-z_traj[i-1]
                ax.arrow(
                    x_traj[i], 
                    z_traj[i], 
                    dx1_in, dy1_in, 
                    shape='full', 
                    lw=0, 
                    length_includes_head=True, 
                    head_width=0.15,
                    color=cmap(norm(np.log10(K_eV)))
                )
                
    ax.set_xlim(x.min()/Re, x.max()/Re)
    ax.set_ylim(z.min()/Re, z.max()/Re)
    
    ax.set_xlabel("Earth radii $R_E$")
    ax.set_ylabel("Earth radii $R_E$")
    
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    # horizontal colorbar above plot
    cbar = fg.colorbar(
        sm,
        ax=ax,
        orientation="horizontal",
        pad=0.005,
        location="top",
        fraction=0.0498
    )

    # Label ABOVE the colorbar
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Proton energy [eV]", labelpad=8)

    # Tick positions
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.set_ticks(
        [np.log10(min(ev_array)), np.log10(max(ev_array))], 
        labels=["low", "high"]
    )
    
    plt.show()