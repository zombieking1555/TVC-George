---
title: "George: My Thrust-Vector-Controlled Drone"
github: "https://github.com/zombieking1555/TVC-George"
description: "A thrust-vectoring, single-propellor drone, featuring a gimballing propellor used for balance, hover, and flight of the drone."
created_at: "2026-11-29"
total_time: "5 Hours"
---

## December 1, 2026: <2d Simulator!>

With nothing more than a crazy idea, I wanted to verify the project first in simulation. I decided to go down the path of Python, and working with Codex, I was able to get the first version of the simulator working. Version one helped me visualize thrust on a solid body, but no control was implemented yet.

![initial spin](/journal-assets/dec-one/media1.gif)

Of course, a solid body tumbling through space isn't particularly any use for a drone, and before moving onto this next step, we have to understand the *state* of the drone.

In 2d, there is 6 main variables we need to keep track of: [x, vx, z, vz, θ, ω]. Using these 6 states, we can effectively understand exactly how the 2d object is traveling in space. The ultimate goal for this drone is to reach, and maintain, a specific state: [0, 0, 0.5, 0, 0, 0]. To move from one state to the next, we will use our gimballing thrust source! Of course, it's not as simple as a-to-b, because our states are coupled together. Want to move one meter along the x-axis? Gimballing thrust to get there will also cause a rotation. Need to rotate back? well, now you're moving backwards along the x-axis. To solve this, we start controling with something called **LQR**. Here's a demo of that:

![initial lqr](/journal-assets/dec-one/media2.gif)

And there we go! Now, we're able to track from state to state, to eventually reach [0, 0, 0, 0, 0, 0], in this case. Of course, we're going pretty slow, and thats in an ideal simulation with no sensor noise. In these kinds of systems, an LQR, or Linear Quadratic Regulator, does a great job. It's able to find a linear relationship between your state variables, and output a control command to our thrust vector (a gimballing propellor, in this case!). In real life, *with* sensor noise, gimbal and propellor delays, and system model imperfections, that relationship isn't going to be linear anymore. As such, we adopt a different approach, NMPC control (Nonlinear Model Predictive Control):

![initial nmpc](/journal-assets/dec-one/media3.gif)

As you can see here, we never reach our setpoint of [0, 0, 0, 0, 0, 0]. That's because a badly tuned NMPC can often be worse than a linear approximation. The main method of tuning an NMPC is with state weights. We weight how important it is for certain variables of our state to reach the reference state [0, 0, .5, 0, 0, 0]. By weighting our X and Z axes a little higher, and starting from ground, we get a much more accurate 2d simulator:

![grounded nmpc](/journal-assets/dec-one/media4.gif)

With that, our 2d simulator is about maxxed out! Time to move onto 3D next time :)

**Total time spent: 5h**