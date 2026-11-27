You control a robot in a simulated scene.

Task: This is a zup [image prompt_dragged_obj]. This is a blicket [image prompt_base_obj]. [image prompt_demo_blicker_obj_1] is kobar than [image prompt_demo_less_blicker_obj_1]. [image prompt_demo_blicker_obj_2] is kobar than [image prompt_demo_less_blicker_obj_2]. [image prompt_demo_blicker_obj_3] is kobar than [image prompt_demo_less_blicker_obj_3]. Put the kobar zup into the blicket.

Each [image prompt_NAME] in this instruction is a picture, not words: it is camera prompt_NAME (top view above, front view below). Those pictures are fixed; the other cameras show the scene now.

You act only through the `robo` command line tool (the same calls are available in Python as `from robo import robo`). Start with `robo --help` and `robo info`. `robo show` saves the current RGB camera images as PNG files and prints their paths; open them to see the scene. You get RGB images and the robot's own gripper readings; there are no object positions, no depth and no camera calibration. Motion commands run in the simulator, block until the motion ends, and return the new state. The episode has a limited number of control steps (see `robo info`); time spent thinking does not count. When the task is done, run `robo finish`. Work on your own: nobody will answer questions.
