"""robo: command line tool for the robot in this task (the same calls as `from robo import robo` in Python).

    robo info                                  instruction, arms, cameras, step limit, motion limits
    robo state                                 gripper poses, step count, success, done, last command's feedback
    robo show [CAMERA ...]                     save camera images under /app/obs and print the PNG paths
    robo move [--arm A] [--dx M] [--dy M] [--dz M]          translate the gripper (world frame, metres)
    robo move_to [--arm A] X Y Z                            move the gripper to a world position (metres)
    robo rotate [--arm A] [--roll D] [--pitch D] [--yaw D] [--frame world|tool]   turn the gripper (degrees)
    robo gripper [--arm A] VALUE               0 closed .. 1 fully open
    robo home [--arm A|all]                    back to the starting pose
    robo wait [STEPS]                          hold still for some control steps
    robo finish                                end the episode now
    robo pick_place --pick X Y Z --place X Y Z [--yaw D]      (robots with motion primitives only)
    robo push --start X Y --end X Y                         (robots with motion primitives only)
    robo call OP [KEY=VALUE ...]               any other command listed by `robo info` (values are JSON or text),
                                               e.g. robo call drive forward=0.3 turn=15

Every command but show prints one JSON object. Motion commands print the new state.
"""
import argparse
import json
import sys

from . import EpisodeOver, Robot


def main(argv=None):
    p = argparse.ArgumentParser(prog="robo", description=__doc__.split("\n\n")[0],
                                epilog=__doc__.split("\n\n", 1)[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    sub.add_parser("state")
    s = sub.add_parser("show")
    s.add_argument("cameras", nargs="*")
    s = sub.add_parser("move")
    s.add_argument("--arm")
    for k in ("dx", "dy", "dz"):
        s.add_argument("--" + k, type=float, default=0.0)
    s = sub.add_parser("move_to")
    s.add_argument("--arm")
    for k in ("x", "y", "z"):
        s.add_argument(k, type=float)
    s = sub.add_parser("rotate")
    s.add_argument("--arm")
    for k in ("roll", "pitch", "yaw"):
        s.add_argument("--" + k, type=float, default=0.0)
    s.add_argument("--frame", default="world", choices=("world", "tool"))
    s = sub.add_parser("gripper")
    s.add_argument("--arm")
    s.add_argument("value", type=float)
    s = sub.add_parser("home")
    s.add_argument("--arm", default="all")
    s = sub.add_parser("wait")
    s.add_argument("steps", nargs="?", type=int, default=10)
    sub.add_parser("finish")
    s = sub.add_parser("pick_place")
    s.add_argument("--pick", nargs=3, type=float, required=True)
    s.add_argument("--place", nargs=3, type=float, required=True)
    s.add_argument("--yaw", type=float, default=0.0)
    s = sub.add_parser("push")
    s.add_argument("--start", nargs=2, type=float, required=True)
    s.add_argument("--end", nargs=2, type=float, required=True)
    s = sub.add_parser("call")
    s.add_argument("op")
    s.add_argument("args", nargs="*", metavar="KEY=VALUE")
    a = p.parse_args(argv)
    robo = Robot()
    try:
        if a.cmd == "info":
            out = robo.info()
        elif a.cmd == "state":
            out = robo.state()
        elif a.cmd == "show":
            robo.show(*a.cameras)
            return 0
        elif a.cmd == "move":
            out = robo.move(a.dx, a.dy, a.dz, arm=a.arm)
        elif a.cmd == "move_to":
            out = robo.move_to(a.x, a.y, a.z, arm=a.arm)
        elif a.cmd == "rotate":
            out = robo.rotate(a.roll, a.pitch, a.yaw, frame=a.frame, arm=a.arm)
        elif a.cmd == "gripper":
            out = robo.gripper(a.value, arm=a.arm)
        elif a.cmd == "home":
            out = robo.home(a.arm)
        elif a.cmd == "wait":
            out = robo.wait(a.steps)
        elif a.cmd == "finish":
            out = robo.finish()
        elif a.cmd == "pick_place":
            out = robo.pick_place(a.pick, a.place, a.yaw)
        elif a.cmd == "push":
            out = robo.push(a.start, a.end)
        elif a.cmd == "call":
            kw = {}
            for kv in a.args:
                if "=" not in kv:
                    raise ValueError("argument %r is not KEY=VALUE" % kv)
                k, v = kv.split("=", 1)
                try:
                    kw[k] = json.loads(v)
                except ValueError:
                    kw[k] = v
            out = robo.call(a.op, **kw)
        else:
            raise ValueError("unknown command %s" % a.cmd)
    except (ValueError, EpisodeOver) as e:
        print(json.dumps({"error": str(e)}))
        return 1
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
