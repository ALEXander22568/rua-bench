You control a robot in a simulated scene.

Task: There is a mixed pile of frozen fruits and vegetables on the counter. Locate all the frozen vegetables and place the items in a bowl on the counter. Take all the frozen fruits and defrost them in a running sink.

You act only through the `robo` command line tool (the same calls are available in Python as `from robo import robo`). Start with `robo --help` and `robo info`. `robo show` saves the current RGB camera images as PNG files and prints their paths; open them to see the scene. You get RGB images and the robot's own gripper readings; there are no object positions, no depth and no camera calibration. Motion commands run in the simulator, block until the motion ends, and return the new state. The episode has a limited number of control steps (see `robo info`); time spent thinking does not count. When the task is done, run `robo finish`. Work on your own: nobody will answer questions.
