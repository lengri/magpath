### magpath

magpath is a simple model of Earth's magnetic field. Field lines can be easily calculated using
`magpath.Bcart()` and plotted using `matplotlib.pyplot.streamlines`. It is also possible to trace the
paths of charged particles from an initial position (which can be initialised using `magpath.spherical_to_cartesian()` and `magpath.make_initial_velocity_toward_center()`) using `magpath.integrate_particle()`. Below is the output of the example script.

![Example plot](examples/pic.png)

Created by: Lennart Grimm