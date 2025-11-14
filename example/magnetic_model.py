import matplotlib.pyplot as plt
from palettable.colorbrewer.sequential import Oranges_7 as cmap
cmap = cmap.mpl_colormap
import matplotlib.cm as cm
import numpy as np
import magpath as pmp

Re = pmp.CONSTANTS["Re"]
mp = pmp.CONSTANTS["mp"]
qe = pmp.CONSTANTS["qe"]

n = 1000
Bstren = np.zeros((n,n))
x = np.linspace(-4*Re, 4*Re, n)
z = np.linspace(-4*Re, 4*Re, n)

X, Z = np.meshgrid(x, z)
Y = np.zeros_like(X)
B = pmp.Bcart(X, Y, Z)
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
        r0 = pmp.spherical_to_cartesian(10*Re, np.radians(theta), np.radians(0))
        # initial kinetic energy: 1 GeV proton = 1e9 eV
        
        p0, v0 = pmp.make_initial_velocity_toward_center(r0, K_eV, pitch_deg=0, gyro_phase_deg=0.0)
        
        # choose dt: small fraction of gyroperiod. estimate gyrofrequency: omega = qB/(gamma m)
        B_local = pmp.Bcart(r0[0], r0[1], r0[2])[0]
        Bmag = np.linalg.norm(B_local)
        dt = 0.001
        #print("B_local (T) =", Bmag, "gamma=", gamma, "gyroperiod(s)=", 2*np.pi/omega)
        r_hist, p_hist, hit = pmp.integrate_particle(r0.copy(), p0.copy(), q=+qe, m=mp, dt=dt, nsteps=200000)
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