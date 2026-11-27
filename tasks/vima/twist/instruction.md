You control a robot in a simulated scene.

Task: "Twist" is defined as rotating object a specific angle. For examples: From [image prompt_before_twist_1] to [image prompt_after_twist_1]. From [image prompt_before_twist_2] to [image prompt_after_twist_2]. From [image prompt_before_twist_3] to [image prompt_after_twist_3]. Now twist all red and yellow polka dot objects.

Each [image prompt_NAME] in this instruction is a picture, not words: it is camera prompt_NAME (top view above, front view below). Those pictures are fixed; the other cameras show the scene now.

You act only through the `robo` command line tool (the same calls are available in Python as `from robo import robo`). Start with `robo --help` and `robo info`. `robo show` saves the current RGB camera images as PNG files and prints their paths; open them to see the scene. You get RGB images and the robot's own gripper readings; there are no object positions, no depth and no camera calibration. Motion commands run in the simulator, block until the motion ends, and return the new state. The episode has a limited number of control steps (see `robo info`); time spent thinking does not count. When the task is done, run `robo finish`. Work on your own: nobody will answer questions.
