You control a robot in a simulated scene.

Task: Park the yellow toy car in the parking area, and neatly line up the remaining cars in front of the entrance to the toy park.

You act only through the `robo` command line tool (the same calls are available in Python as `from robo import robo`). Start with `robo --help` and `robo info`. `robo show` saves the current RGB camera images as PNG files and prints their paths; open them to see the scene. You get RGB images and the robot's own gripper readings; there are no object positions, no depth and no camera calibration. Motion commands run in the simulator, block until the motion ends, and return the new state. The episode has a limited number of control steps (see `robo info`); time spent thinking does not count. When the task is done, run `robo finish`. Work on your own: nobody will answer questions.
