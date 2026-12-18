from __future__ import annotations

import argparse

from greenhouse_sim.control import MPC, Lyapunov, PurePursuit, follow_path
from greenhouse_sim.planning import astar, path_length, rrt, shortcut
from greenhouse_sim.world import Greenhouse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="greenhouse-sim",
        description="Plan a route in the greenhouse and simulate the robot following it.",
    )
    parser.add_argument("--mission", choices=["deliver", "harvest"], default="deliver",
                        help="deliver: from the charger to the storage area. harvest: sweep every aisle.")
    parser.add_argument("--planner", choices=["rrt", "astar"], default="rrt", help="Planner for the deliver mission.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for RRT.")
    parser.add_argument("--controller", choices=["lyapunov", "pure-pursuit", "mpc"], default="lyapunov",
                        help="Path tracking controller.")
    parser.add_argument("--speed", type=float, default=0.5, help="Reference speed in m/s.")
    parser.add_argument("--plots", action="store_true", help="Also show the map and the control signals.")
    parser.add_argument("--no-3d", action="store_true", help="Skip the 3D animation.")
    parser.add_argument("--gif", metavar="FILE", help="Save the 3D animation to a GIF instead of opening a window.")
    parser.add_argument("--stl", metavar="DIR", help="Use another folder of STL models (see STL_LAYOUT in viewer.py).")
    parser.add_argument("--simple", action="store_true", help="Draw the scene with basic shapes instead of the STL models.")
    args = parser.parse_args(argv)

    world = Greenhouse.default()
    grid = world.occupancy_grid()
    if args.mission == "harvest":
        path = world.harvest_route()
    else:
        planner = astar if args.planner == "astar" else rrt
        kwargs = {"seed": args.seed} if args.planner == "rrt" else {}
        path = shortcut(planner(grid, world.charge_point, world.deposit_point, **kwargs), grid, seed=args.seed)

    controller = {"lyapunov": Lyapunov, "pure-pursuit": PurePursuit, "mpc": MPC}[args.controller](speed=args.speed)
    result = follow_path(path, controller=controller)
    print(f"Path length:   {path_length(path):.2f} m")
    print(f"Time:          {result.t[-1]:.1f} s ({'goal reached' if result.reached else 'goal not reached'})")
    print(f"MSE:           {result.mse:.2e} m²")
    print(f"IAE:           {result.iae:.2e} m·s")

    if args.plots or args.no_3d:
        import matplotlib.pyplot as plt

        from greenhouse_sim.plots import plot_map, plot_signals

        plot_map(grid, path, result)
        plot_signals(result)
        plt.show(block=args.no_3d)

    if args.no_3d:
        return
    from greenhouse_sim.viewer import Simulator

    if args.gif:
        Simulator(world, off_screen=True, stl_dir=args.stl, simple=args.simple).save_gif(result, args.gif, path=path)
        print(f"Saved {args.gif}")
    else:
        Simulator(world, stl_dir=args.stl, simple=args.simple).animate(result, path=path)


if __name__ == "__main__":
    main()
