---
title: "George: My Thrust-Vector-Controlled Drone"
github: "https://github.com/zombieking1555/TVC-George"
description: "A thrust-vectoring, single-propellor drone, featuring a gimballing propellor used for balance, hover, and flight of the drone."
created_at: "2026-11-29"
total_time: "39 Hours"
---

## December 1, 2026: 2d Simulator!

With nothing more than a crazy idea, I wanted to verify the project first in simulation. I decided to go down the path of Python, and working with Codex, I was able to get the first version of the simulator working. Version one helped me visualize thrust on a solid body, but no control was implemented yet.

![](https://fabricate.hackclub-assets.com/3c80e43a683bd315f308d0dd999aa8f50b92f2d23c27e0dd42e1515e310e5622/image-gif/media1.gif)

Of course, a solid body tumbling through space isn't particularly any use for a drone, and before moving onto this next step, we have to understand the *state* of the drone.

In 2d, there is 6 main variables we need to keep track of: [x, vx, z, vz, θ, ω]. Using these 6 states, we can effectively understand exactly how the 2d object is traveling in space. The ultimate goal for this drone is to reach, and maintain, a specific state: [0, 0, 0.5, 0, 0, 0]. To move from one state to the next, we will use our gimballing thrust source! Of course, it's not as simple as a-to-b, because our states are coupled together. Want to move one meter along the x-axis? Gimballing thrust to get there will also cause a rotation. Need to rotate back? well, now you're moving backwards along the x-axis. To solve this, we start controling with something called **LQR**. Here's a demo of that:

![](https://fabricate.hackclub-assets.com/bb406f41a6de035482d857ed11f1c0399371a420321574f4f67d91712b765d6a/image-gif/media2.gif)

And there we go! Now, we're able to track from state to state, to eventually reach [0, 0, 0, 0, 0, 0], in this case. Of course, we're going pretty slow, and thats in an ideal simulation with no sensor noise. In these kinds of systems, an LQR, or Linear Quadratic Regulator, does a great job. It's able to find a linear relationship between your state variables, and output a control command to our thrust vector (a gimballing propellor, in this case!). In real life, *with* sensor noise, gimbal and propellor delays, and system model imperfections, that relationship isn't going to be linear anymore. As such, we adopt a different approach, NMPC control (Nonlinear Model Predictive Control):

![](https://fabricate.hackclub-assets.com/e2322c3f8e29579dd9a65eac28f5cf2244bdad0710334a173f1e34ea00f2383f/image-gif/media3.gif)

As you can see here, we never reach our setpoint of [0, 0, 0, 0, 0, 0]. That's because a badly tuned NMPC can often be worse than a linear approximation. The main method of tuning an NMPC is with state weights. We weight how important it is for certain variables of our state to reach the reference state [0, 0, .5, 0, 0, 0]. By weighting our X and Z axes a little higher, and starting from ground, we get a much more accurate 2d simulator:

![](https://fabricate.hackclub-assets.com/220ad5f493314e0ae108bfe1e066c801bf4a52a4ff580805c31a7adfc51bca11/image-gif/media4.gif)

With that, our 2d simulator is about maxxed out! Time to move onto 3D next time :)

**Total time spent: 5h**

## December 2, 2026: Upgrading to 3D Sim

In the last entry, we learned about LQR and NMPC as methods to control our thrust vectoring and stabilize our drone. Expanding on that, there is a main pro and con about each:
**LQR**:

- Pro: Faster compute for a relatively accurate control loop.
- Con: Loses accuracy with sensor noise, actuation delays, and model inconsistiencies that are bound to come up in real life.

**NMPC**

- Pro: Amazing at modeling the nonlinear relationship that relates state variables in our drone.
- Con: Takes much longer to compute a solution to move from target to reference state.

In our 2d model, we had 6 state variables: [x, vx, z, vz, θ, ω]
Now, in 3d, we have a lot more: [x, vx, y, vy, z, vz, φ, p, θ, q, ψ, r]
<small>(where p, q, and r are angular velocities of roll, pitch, and yaw)</small>

This further increases compute for NMPC and LQR, but makes NMPC take especially more time for compute.

Luckily, we can split our control loop into two main sections:

1. **Reaching Target State:** This is the control that will bring our drone from the ground to a hover. It will require more precise control and larger movement of the drone through space.
2. **Maintaining Target State:** This is the period of control that prevents our drone from falling out of a hover. In this phase, the drone will experience less movement, as its only job now is to stay stable.

I don't know about you, but this looks like a nice situation where we can use both control types, NMPC to precompute a maneuver to target state, and LQR in real time to hover:

![](https://fabricate.hackclub-assets.com/987e98ac6a97808574bb5dbc60b8a691834837dcaecdb011dbd5ba2dafdd6edb/image-gif/media1.gif)

Well, that didn't exactly go to plan. NMPC never transitioned to LQR, and that's because we never got close enough to reference state. In software, to initiate the switch, the drone needs to reach within 5 centimeters of the reference state in all axes, and looking at the graph below,

![](https://fabricate.hackclub-assets.com/d117ed7ef21eb46833d6e4845ffb83da634f5e043181b8071306784341a17697/image-png/12-2-media2-3drun-one-analysis.png)

We can clearly see that by the end of the simulation, x is sagging below its reference at 0 by quite a bit. Tuning our NMPC can fix this up.

```python
position: tuple[float, float, float] = (20.0, 20.0, 30.0)
velocity: tuple[float, float, float] = (6.0, 6.0, 10.0) 
```

to:

```python
position: tuple[float, float, float] = (100.0, 100.0, 200.0)
velocity: tuple[float, float, float] = (15.0, 15.0, 20.0)
```

Makes our controller a lot more aggressive, and allows us to reach the reference state much more easily. Let's take a look and see how it worked out:

![](https://fabricate.hackclub-assets.com/0491b765a880e8c2ff719634012a453470eb51a13ad8b687b756033d6ea4feae/image-gif/media3.gif)

Well... that didn't look great. NMPC reached setpoint and successfully transitioned to LQR, but as soon as that transition happened, we lost control completely. Looking at the graph, this is confirmed:

![](https://fabricate.hackclub-assets.com/1d8dc4d501208c48b9735e8133a61f9b461cf5cc42adc9a11344e1fc66c268d7/image-png/12-2-media4-3drun-two-analysis.png)

<small>Blue shading represents NMPC, Orange shading represents LQR. Notice everything goes out of whack during LQR</small>

Looks like there is some more code to tune.

if you want to learn more about LQR or NMPC, take a look at these links! I thought they were pretty good.
- **LQR**: [https://makeitworklab.com/linear-quadratic-regulator-lqr-explained/](https://makeitworklab.com/linear-quadratic-regulator-lqr-explained/)
- **NMPC**: [https://www.bohrium.com/en/sciencepedia/feynman/keyword/nonlinear_mpc](https://www.bohrium.com/en/sciencepedia/feynman/keyword/nonlinear_mpc)

**Total time spent: 5h**

## December 3, 2026: 3D Sim Tuning and Initial Hardware Planning

Last time, we ended off with some errors in our NMPC > LQR Handoff. Luckily, there were a few things that were able to get fixed today. 

1. NMPC does a lousy job because it can't see ahead:

If You dont know how NMPC works already, here is a quick recap: NMPC is a control method that creates a model of a nonlinear system (a TVC drone with sensor noise, for example.) and creates a solution to get from an initial state to a target state by checking **As Many** options as possible. That is mainly controlled by a few things, namely `Horizon_Steps` and `Max_Iterations`. Horizon steps represents how far we look into the future to plan what we're doing now, and Max Iterations tells us how many times our controller is going to try to find a better solution to get to the target state. In our case, Horizon steps was previously only 6, giving us .3 seconds of look-ahead. Now, at 12 horizon steps, we look further ahead and we're able to find a more optimal path to [0,0,.5,0,0,0].

2. LQR Gets a Bounded Integral Position Trim

The main thing about LQR is that while its faster than NMPC, it's not as accurate. A linear model will always be an approximation of a nonlinear system, and as such, we will have error compile within the system. When this error was previously not corrected, it built up so much that it caused the drone to **spin out of control** in sim. Using a Integral Trim, I was able to help correct this error and keep the system more stable overall.

Ultimately, this led to the following run:

![](https://fabricate.hackclub-assets.com/133902aec65ba3e44a14cfc7a31841e5e6679c351ae1327bb741fd0524247b14/image-gif/media1.gif)


Finally, sim works, and I can move on in this project.

**Part Two: The Motor**

One of the most important things about this system is, of course, the propulsion. I'm making a propellor spin with a motor to cause this propulsion, but there's a little caveat that makes this more difficult for us. Say, for example, we had just one motor spinning one propellor on the bottom of our drone. This would work great, until we realize that our entire drone body starts rotating in the opposite direction of our motor, due to something called Counter-tourqe. This is caused because, as Newton taught us, every action has an equal and opposite reaction. So, because our motor makes a rotational force down in one direction, it also creates a rotational force in the opposite direction, upwards, which causes a lot of instability and things I dont want to deal with. This led me to think of two ways to counterract it:

1. Add stabilizing propellor fans on the sides of the drone body

This would involve adding additional actuators to literally push the drone, opposing the counter-torque. It would work, but it sounds like a lot of extra complexity, so I decided to explore option two first:

2. Use a coaxial motor to spin 2 propellors in opposite directions

Instead of balancing out the counter-torque ourselves, we embrace it by making two identical motors, hopefully creating the same counter-torque, spin the opposite way on top of each other, both with their own propellors directing thrust downwards. This allows us to have our downward thrust while cancelling our spinning forces so that we can stay nice and still while in flight. In fact, I chose this coaxial motor [from amazon](https://www.amazon.com/dp/B07D7SYPMK?lv=shuf&hvlocphy=104521&linkCode=df0&psc=1&hvnetw=o&hvadid=80195839595022&hvbmt=be&hvlocint=&hvdev=c&hvocijid=2404447492833979234-B07D7SYPMK-&hvqmt=e&hvexpln=0&tag=bingshoppinga-20&hvtargid=pla-4583795316056228&channelId=69&ref_=asc_df_B07D7SYPMK&plpRedirect=mhFallback):

![](https://fabricate.hackclub-assets.com/52bbfa4a4e384c10b3909e1cb92aa809ccd9a9faff96319bb6d7a8bb034a16a9/image-jpeg/coaxmotor.jpg)


That's all the work I got done today. Tomorrow, I'll put some more work into mapping out other necessary components!

**Total time spent: 2.5 Hours**

## December 4, 2026: Battery Calculation and PCB Hardware

Jumping right in from last time, we have a motor chosen for the TVC Drone! Today, I did more research to find an appropriate battery, along with some other sensors that will be very helpful in localizing during flight.

To find an appropriate battery for the motor (and other peripherals I'll need for the project) I started on Digikey with this helpful article about understanding RC power systems: [https://sc-a.digikeyassets.com/en/blog/understanding-rc-power-system-basics](https://sc-a.digikeyassets.com/en/blog/understanding-rc-power-system-basics)

To begin the calculations, I took an educated guess on a good battery for the job and chose the **Zeee 3S LiPo Battery 2200mAh 11.1V 50C**

![](https://fabricate.hackclub-assets.com/464c37ed555618f2469e43770f7a553fbc96c1a1e8a6478c623912fa3f7e1628/image-webp/battery.webp)


Doing the "Fuzzy Math" discussed in the article, we:

1. Multiply our motor weight, `170g`, by `3.5` to get a rough max wattage of `595W`.
2. We have a max battery voltage of 11.1, so dividing `595` by `11.1` has us drawing `53.6 A` to achieve maximum RPM. 
3. Using the LiPo capacity and amperage from our motor, we get a sustained flight of `2.2 Ah / 53.6` = .041 Hours, or **2.46 minutes**. This seems very short, and it is, but when you think about the fact that we will almost never be drawing this much current, and will be only balancing the weight of the drone for basically the entire flight, we get a more reasonable flight time for the purpose of this project. Referencing [this datasheet](https://manuals.plus/asin/B07Q6JPJQW), I can presume we could get a solid 5 minutes out of this battery, more than enough to do some hovering.
4. With a batteries' C-rating and Capacity, we can find a theoretical max current draw by multiplying: `50C * 2.2 Ah` = **110 A** theoretical maximum.
5. This gives us plenty of headroom even when our motor is pulling max current, something it likely won't be doing very often.

Combining all of these factors together tells me this battery should be sufficient to move forward with.

**Part 2: Sensors**

Beginning this search, we need to understand the baseline requirements of our system. From there, we can narrow down and specify in a way that fits our needs. 

Here is what my flight computer **MUST** do in order to know its state:

1. Maintain reliable measurement of rotation
2. Maintain reliable measurement of x, y, and z position
3. Maintain repliable measurement of velocity (linear and angular)

Knowing this, I deduced a list of sensors I plan to implement into the flight computer:

1. IMU (gyro + accelerometer): Measure angular velocity and linear acceleration
2. Barometer: Estimate an absolute z-value for our drone
3. GPS: recieve position and velocity during flight
4. Magnetometer: measure exact yaw to reference in keeping the drone rotationally stable
5. Optical Flow Sensor: Estimate movement relative to the ground (complements GPS)
6. Rangefinder (pointing down): measure distance to the ground, (complements Barometer)

You will see I have some repeat forms of data collection on this list, and that's because I don't want to have to rely on one sensor for the only "source of truth" on a state variable. The more data, the more accurate we can make the measured drone state.

For reference, take a look at this sensor matrix, which I made myself:

![](https://fabricate.hackclub-assets.com/14d86914cf2df03667b4cff2e8e2d8792dd357cd6055c74e3dcf18f41e39e736/image-png/sensormatrix.png)

That's all for now. I'll be working more until next time!

**Total Time Spent: 1 Hour**

## December 5, 2026: PCB Component Research

Today I spent more time researching components, sensors, and hardwares to create my flight computer PCB, along with additional sensors to round out the drone state estimation. I'll be going through the list, and explaining the reasons for picking all of my components. Additionally, you can find links to everything within my `TVC-George` repository in `hardware.csv`, or at this link: [https://github.com/zombieking1555/TVC-George/blob/main/hardware.csv](https://github.com/zombieking1555/TVC-George/blob/main/hardware.csv).

### 1. LSM6DSLTR (IMU / Accel)

This 6-axis sensor is what will provide rotation and acceleration data for the drone. It has up to 16g accel range, 2000 dps gyro range, and a 6.66 kHz update rate, while running great on 3.3v. Also, it communicates on SPI.

![](https://fabricate.hackclub-assets.com/e5b27a766339715393aabb566a68c035724c3191c3a2fa69f3be55b75e0a0e2b/image-webp/LSM6DSLTR.webp)


In hindsight, these pictures are somewhat mundane. I'll include a couple more in the rest of the journal, but only the ones that are actually interesting.

### 2. BMP388 (Altimeter)

Fun fact! I used this sensor in its Adafruit PCB form for my last project (a flight computer for a rocket). I had only great things to say about it, so I hope to emulate my past success with its wide pressure sensing with very good accuracy (within 25cm). I can update at up to 200 Hz while powering at 3.3v, and I have the option to communicate with SPI or I2C.

### 3. LIS3MDLTR (Magnetometer)

This 3-axis compass will provide a source of truth for drone orientation, assisting the IMU. It supports measurements of up to 1kHZ while running on 3.3v, and communicates over SPI or I2C.

### 4. HGLRC M100-5883 (GPS)

While the GPS itself won't actually be baked into the PCB, it will provide important information to it, particularly our linear positions and velocities. I plan to run a line from the PCB to it a little higher up to get better sensor readings at about 10 Hz and 5v.

![](https://fabricate.hackclub-assets.com/95e0c45e08ba0094df3bdeea17f7472402530a2f8e10c22dfb66db71b9ee5530/image-webp/GPS.webp)


### 5. PMW3901 (Optical Flow)

This sensor also won't be a physical part of the PCB, because it will be pointed down at the ground to measure X and Y velocity, assisting the GPS in providing stable State measurements. It records at up to 121 Hz, runs on 3.3 V, and will communicate over SPI.

![](https://fabricate.hackclub-assets.com/759c383c7a298953cae519437480893119f3d2a09f6edf1202b22e53cda13e06/image-webp/PMW3901.webp)


### 6. TMF8801 (ToF Rangefinder)

I chose this sensor to help out our altimeter in state filtering. It won't be part of the PCB, but will run externally while pointing towards the ground, giving me data at up to 60 Hz, at 3.3 V, over I2C.

### 7. Bits and Pieces

- MEM2075-00-140-01-A: SD card module to create flight logs
- UJ20-C-H-G-SMT-1-P16-TR: USB-C receptacle for debugging
- MP2338GTL-Z: Buck converter to power our PCB from the 11.1V Battery

With all that in mind, there was a lot of stuff on this PCB already, and I was probably going to eventually add more as flight computer needs changed. What was left was the MCU, and I ended up going with an STM32H743VIT6 for now.

![](https://fabricate.hackclub-assets.com/3979245969cd65285abc204e9caca0aa841330e5a7fced4431adcd571f0263f7/image-webp/STM32H743VIT6.webp)


It's a 100-pin chip, which gives plenty of room for all of the sensors; it has a 480 MHz processor, with 2MB of Flash and 1MB of RAM. IT has 6 SPI's, 4 I2C's, 8 UART's, and USB, which checks all of my boxes for what I would ever need. I chose a slightly overzealous chip because I wanted to have enough compute to run more advanced filtering and drone control algorithms.

This research took a while, but I'm excited to start working on the PCB itself. Again, all of my hardware choices in this journal (and future ones!) can be seen right inside the repo at [https://github.com/zombieking1555/TVC-George/blob/main/hardware.csv](https://github.com/zombieking1555/TVC-George/blob/main/hardware.csv). :) Until next time!

**Total Time Spent: 2.5 Hours**

## December 6, 2026: Began PCB Schematic

Today, I jumped right into designing the PCB to incorporate the sensors I researched yesterday into my drone's flight computer. This is my first time making a PCB, and I chose to use KiCad to design it.

To start, I wired up the buck converter responsible for stepping down our 11.1V battery voltage to a clean 3.3V that the components will receive cleanly. I took heavy inspiration from the datasheet's example routing to step down voltage to 5 volts:

![](https://fabricate.hackclub-assets.com/1d631aaf424dc2282e57e4625de93bbcaffdd440bb1207057aefe4e9004700ab/image-png/Buck-Reference-Schem.png)


Here's what I learned about why all of this stuff is needed on this circuit, and why I implemented it into my board:

1. C1: This capacitor sits on the input line, absorbing any spikes and keeping current steady into the chip to make everything nicer on the other side.
2. C4: Running it from SS to Ground creates a sort of "timer" that makes the voltage increase from 0-3.3V at startup nice and controlled, stopping current spikes.
3. C3: A "bootstrap capacitor" (BST, like bootstrap, perhaps?) that ensures the transistor on the inside is fully on.
4. L1: Stores the electrical output of the buck converter, making current consistent for the rest of the PCB.
5. C2: Acts as a final filter for the output voltage to prevent spikes from damaging the board.

And, of course, there are R1 and R2, which actually determine what our final voltage is. Our equation is:
$$V_{OUT} = V_{REF} \times \left(1 + \frac{R_{top}}{R_{bot}}\right)$$ 
where 
$$V_{REF} = 0.5V$$ 
and our resistors are divided to give us a final voltage. in the example, the top resistor has an kΩ value of 90.9, while the bottom has one of 10. Math tells us that it comes out to be a flat 9, and when we add one and multiply by that .5, we get the 5V the example is advertising. In our case, we need 3.3 volts, so we switch out the 90.9kΩ resistor for a 56.2kΩ. Mine looks like this:

![](https://fabricate.hackclub-assets.com/324457caf00cf23d64ef825a7f727ba835cc5169e1c017c4223270a245c9f2bf/image-png/Buck-Schem.png)


Definitely not quite as pretty, but I don't think I'm doing a terrible job considering this is my first try. Today, I only schemed the buck converter, MCU, and IMU, and wiring up those components to each other was quite straightforward. It was very similar to the wiring from my last project with an SD module and Rpi Pico, as both use SPI. Here is my current masterpiece:

![](https://fabricate.hackclub-assets.com/4b5a3c790f7f5d8e941a18c225072b2a07c535bc4f68edcbf31626290e04387b/image-png/PCB-schem.png)


If I've committed any crimes so far that you notice, please don't hesitate to reach out to me and let me know how bad a job I did! I'm excited to keep working on this design, so I'll be writing the next journal after a little more progress :)

**Total Time Spent: 3 Hours**

## December 9, 2026: PCB Cleanup

To be honest, my PCB schematic from a few days ago looked pretty bad. Today, I spent a few hours cleaning everything up, making some slight changes, and learning a little more about KiCad.

### Buck-Converter

The first improvement was modularizing the schematic. Now, instead of a big jumble of wires going everywhere, I'm taking advantage of power symbols and universal labels to establish connections even when things aren't literally *tethered* by wires. That makes the buck converter now look like this:

![](https://fabricate.hackclub-assets.com/3a2661fb3d8891bbc71892eeabecff0ad7dd06665fdae3069c552bae3f93e69c/image-png/buck-schem.png)


The biggest change is that I've implemented a small circuit for the EN pin. This is the pin responsible for actually enabling the buck converter; without it, it wouldn't ever push power through. Looking at the datasheet told me that it will function properly between 1.3 and 6 Volts, meaning I needed to find a way to make sure it receives that when our Input Voltage is anywhere from 5V (USB Power) to 13V (LiPo battery power). So, I'm using a top-bottom resistor divider. 
Using a divider with $R_{\text{top}} = 15\text{ k}\Omega$ and $R_{\text{bottom}} = 10\text{ k}\Omega$ scales our input voltage down by a factor of $\frac{10}{15 + 10} = 0.4$ (40%).
When we input 5 volts, EN gets 2, which is sufficiently over 1.3 for function. When we input 13, EN gets 5.2, which is sufficiently under 6.0V, meaning we will be good for power in either configuration. Of course, we could have used 100kΩ and 150kΩ to get the same 40% ratio. Why didn't I? It's because after reading the datasheet some more, We found that `EN` can pull up to 10 µA of current. If we used the big resistors, that would mean a voltage drop of up to 1.5V is possible (via $V = I \times R$). With that sorted, our buck converter schematic is done for now, and we move on to the next.

### IMU / MCU

I'm putting these two together because they are much smaller in substance of change. First, lets look at the IMU:

![](https://fabricate.hackclub-assets.com/4a8a17cae1aa6d34179107860e984abbc966f0e2df271a699a67294b6f5400a7/image-png/imu-schem.png)


The main improvement here is using global labels instead of long wire lines to connect the IMU to the MCU, allowing me to clean up the rest of the schematic and organize it into sections. Since I'm using SPI here, the only output wire for data is SDO, while the other 3 are inputs from the MCU. Speaking of which, here's what the top half of it looks like now:

![](https://fabricate.hackclub-assets.com/10974d25031e75c7e1d7a6c46f3fdd668e096eb454ec4683a45bb26d7ec1b51e/image-png/mcu-schem.png)


Now, we have some much cleaner wiring up top. Specifically, the VDD/VDDA/VBAT pins have been disconnected and now each have their own separate connections via capacitor to GND. This helps because these pins are all around the board, and when it comes to the PCB, we will have to route 3.3v basically everywhere. I also added a 2-pin module to the BOOT0 pin. Putting a bridge over the top will allow me to connect the pin to 3.3V and enter the bootloader on the MCU for data upload. You can see global labels on the right, which connect over to the IMU as well. 

That's all for now! Our schematic is still quite empty. Next progress will involve wiring out the rest of the components.

![](https://fabricate.hackclub-assets.com/63cf0d11ec4a6c5284f1d034dbc7fd08d8da7cb4f1a21f2b156c324d7a135571/image-png/full-schem.png)

**Total Time Spent: 3.5 Hours**

## December 11, 2026: PCB Schematic Additions

Today, I did some more work on the PCB schematic, wiring up the USB-C module and BMP388. Starting with the USB-C:

![](https://fabricate.hackclub-assets.com/2ffb8d581bde8549c76a8686810a75047414040b189da60e1f23f3bb8815b5da/image-png/USBC-Schematic.png)

This wiring was quite simple compared to some of the circuits I worked on earlier in the project, and that's mainly because most of these pins have at least one buddy doing the same thing:

- VBUS and VBUS_1 both feed into the Buck-Converter to step down 5V to 3.3V to feed our PCB
- DP1 and DP2 both line up with the Data-plus pin on our MCU
- DN1 and DN2 both connect over to Data-minus on the MCU
- All the shield pins connect straight to ground to prevent static from doing anything bad

That's most of what this diagram has going for it. All the repeating is because of the nice plus of USB-C being no orientation bias. In my opinion, the extra pins are much better than being forced into a pesky micro-USB. The hardest part was just finding the correct pins to connect for data on the MCU. After searching the datasheet for a while, I was able to find the pins:

![](https://fabricate.hackclub-assets.com/58cb0f44bc7df15559e2034f0456d9adab83fddb4209df82f892b73fe7f3872a/image-png/USBC-Datasheet.png)

Notice OTG_FS_DP on PA12 and OTG_FS_DM on PA11, corresponding to D+ and D-, respectively. Connecting these up finished the circuit, so I moved on to the BMP.

![](https://fabricate.hackclub-assets.com/ff132d30ebd6bed916337335cffeba7c3787ac0813bb1dbd0440795aaf8c2a12/image-png/BMP-Schematic.png)

The BMP was quite easy to wire up as well, because it works pretty much the same as the IMU over SPI. The SCK, SDI, and SDO pins connect to the same SPI bus as the IMU, and the CSB pin gets its own GPIO. Connecting up ground and power was all that was left, and that rounded out the progress today. Here's the full schematic right now:

![](https://fabricate.hackclub-assets.com/c7cce7ea81cf68d67506c3ecde1f53e8776e281bdf27ce3511b66dd3aa795e21/image-png/Dec11-Progress.png)

**Total Time Spent: 1.5 Hours**

## December 12, 2026: PCB Micro-SD + Magnetometer

Today was a little more time wiring up the hardware components for the flight computer. For the Micro-SD, I started in datasheets, finding the correct MCU pins. the SD writer communicates over four data channels in 4-bit mode (which is what I'm using this time!), as well as with a Command (CMD) protocol. Luckily, some planning ahead assured my MCU was double-compatible with communicating to Micro-SD in this way, leading to this little wiring diagram:

![](https://fabricate.hackclub-assets.com/63dd8f746247aca8a4e59634737e31f16ecf683af5665010d5c09c1112ae4600/image-png/sd-schematic.png)

Up next was the magnetometer, which took its own time. Communicating over SPI was already familiar, so I went out searching through the datasheet for only small answers. Finding the datasheet connection diagram:

![](https://fabricate.hackclub-assets.com/04d347479798bf57f496d9f9f0909392a7418e0159b944304b118ed25026cfa2/image-png/magnetometer-doc.png)

Made the rest of the wiring nice and simple. The cool thing about this magnetometer is that there's a dedicated Data Ready pin right on it. At the moment, I'm not using it because I'll be receiving samples faster from the IMU, and so it's not as important for sensor fusion to know right when a new frame of data is ready to be received from the magnetometer. This quicker work led into this wiring work:

![](https://fabricate.hackclub-assets.com/e135f8bec4ba11f1ede1845c08a2a1e2f1ecde6d04d4b47d16c1f4f2ddbf205a/image-png/mag-schematic.png)

Overall, the schematic is filling up. There are just a few more sensors for me to add before moving straight forward into the PCB design. One last picture of progress so far:

![](https://fabricate.hackclub-assets.com/9a66cf0365177b0ce4252800e4db1cf41beab383b8111d1123ff98f0208d3319/image-png/full-schematic.png)

**Total Time Spent: 1 Hour**

## December 13, 2026: Servo Decisions + CAD Startup

Today, I took a break from PCB design to decide on actuation for my coaxial-propeller thrust source and get some things going in CAD for use later. First up, the servo: I decided on the **GDW DS290MG** micro-servo for a mix of strength, durability, price, and weight. It's small enough that it will be manageable for my design, has extremely low backlash that's going to help a lot when it comes to precise gimballing, and generates a good amount of torque in the 4.8V-8.4V range. There wasn't a model anywhere, but following a drawing, I was able to CAD up this:

![](https://fabricate.hackclub-assets.com/961988ddb0aceea9e1538da41aa4d1b96f1d3af6b4202c9c73b1862207233701/image-gif/SpinningServo-Gif.gif)


Moving right along to the motor, I got started right away with the modeling. As a reminder, I'll be using the CRM 2208 Coaxial dual-motor for my propeller design, and the available measurements were... questionable at best:

![](https://fabricate.hackclub-assets.com/28193ea37b7c1b34a047b47bf399996895e66c575b030287e733ff0e88d540c6/image-png/2208-Measurement.png)

I did try my very best to be somewhat accurate, and I was happy enough with this result:

![](https://fabricate.hackclub-assets.com/d6307d941a757f5bd3875f951e19c299c1bf0f42cc778e7bf0abed6cd94770eb/image-png/CRM2208-Cad.png)

With the first design session out of the way, I've opened a new can of worms as far as ways to build this project go. At least I like to CAD.

**Total Time Spent: 2 Hours**

## December 14, 2026: Inner Gimbal CAD Progression

This is a shorter log, but I spent a couple of hours today running through some more CAD for the gimbaling propeller. Currently, I'm working on the inner gimbal, but more linkages are needed before I can call it complete. The Gimbal tube is about 6 inches long in the current design, with the servo mounted directly onto the rotating ring. I need to link up the servo arm to the tube itself, but I've thought of some improvements on the current design that I'll implement first:

1. Make the tube shorter, pushing down the rotation axle closer to the motor. This will bring the pivot point closer to the main mass, requiring less torque out of the servo to make the same rotation.
2. Thicken the main tube a little. It might be a little too thin now, which could cause bending and inconsistency in control later on.
3. Reassess movement freedom: currently, the gimbal sits at just over 11 degrees of rotation on both sides of directly vertical, which should be plenty for the thrust-vectoring aspect of this project. Thickening the main tube might affect this freedom, so reassessing before committing to the idea, and verifying in the sim, should resolve this issue with testing.

Here's today's progress:

![](https://fabricate.hackclub-assets.com/73add365cf78587d5b2a79c5082765a5bba73655578103bb4ec9a8940588b90e/image-gif/InnerGimbalGif.gif)

**Total Time Spent: 2 Hours**

## December 18, 2026: Inner Gimbal Linkages + Outer Foundation

Another shorter log today, but I spent a few more hours cleaning up the model and finishing the linkages for the inner gimbal. Starting with a servo and pivoting tube from last time, some quick research led me towards a plan to use music wire to connect the two. It will tie their movement together, allowing me to run the servo to actuate the tube. Space and torque are starting to become a concern, and as such, I'm hoping to modify the motor mount to secure it closer to the rotation axis. Outer gimbal coming soon!

![](https://fabricate.hackclub-assets.com/b35b392a84a93fb12b46508ad574e4955fa69ba944b95fc5a2ae099851d03953/image-gif/InnerGimbalFull.gif)

**Total Time Spent: 2.5 Hours**

## December 20, 2026: Outer Gimbal + Full Gimbal Assembly

Today I worked on putting together the outer gimbal for my thrust-vectoring propeller. I extended the inner gimbal up slightly and expanded the diameter of the mounting ring from the rest of the inner gimbal to give me a little more room to fit in the outer servo later on. I wanted to keep the outer gimbal more compact rather than less, and I still definitely need some iteration on it (looking at the almost floating servo here). Here is what I got so far:

![](https://fabricate.hackclub-assets.com/93655278d1a30045adca661be1e809c607f9ae0539e495064dd8e166d002c5a4/image-jpeg/OuterGimbalCad.jpeg)

Assembling the outer with the inner gimbal was honestly pretty fun; with my experience from last time, setting up the linkage was simple and quick. Now that I know the rough footprint of this mechanism, I shortened down the center mounting tube, leaving me with a relatively nice-looking gimbal setup:

![](https://fabricate.hackclub-assets.com/4207f72abe7af577c0ead62d90b042e5cb77755a614976a2552927e9e9cec7a2/image-gif/InnerOuterGimbalGif.gif)

There's a lot more work to be done on this project across several areas; I'm excited to keep working on it!

**Total Time Spent: 2.5 Hours**

## December 21, 2026: Wiring External Sensors 

Today was back to KiCad, where I wired in the three external sensors:
1. GPS: Needs to be far away from everything else to maintain reliable sensor readings. I plan to elevate it near the top of the drone.
2. Optical Flow Sensor: Reads x/y movement, so it needs to face the ground and see it without obstruction
3. ToF Sensor: Same reasoning as the Optical flow sensor, except it's used as an additional Z-axis measurement.

For this, I'm using JST connectors to allow modularity of the system and a tight fit that won't come undone from vibration during flight. See the wiring for optical flow and GPS here:

![](https://fabricate.hackclub-assets.com/e080385b3de6121b26b5facbf1904f8dc304feac3875ecd99bd248ce85f04b89/image-png/OpticalFlow-And-GPS.png)

The GPS is my first sensor to communicate over UART, meaning it gets its own two pins on the MCU. The Optical Flow sensor, on the other hand, communicates on SPI, which made it easy to hook up to the rest of the bus that includes the IMU, BMP, and Magnetometer.

Finally was the ToF sensor:

![](https://fabricate.hackclub-assets.com/89e40fc3ad66b86e97e53125fdd06b3fc1548204789d989c1ae3b176c8b1d285/image-png/ToF.png)

I decided on an Adafruit module that communicates solely over I2C, meaning it uses its own GPIOs as well. 

Here's a picture of the full schematic. It's coming close to completion, and I'll be starting PCB routing soon.

![](https://fabricate.hackclub-assets.com/7ca4855f4a808075212f5334018fb7cf3ba9a5fd79a1598cd1ec50192e13d91c/image-png/FullSchem.png)

**Total Time Spent: 1 Hour**

## December 22, 2026: 5-Volt Circuits

Today, I figured out how I plan to connect the servos to both power and signal. The challenging thing here is that our battery runs at around 11.8v, our computer runs on 3.3, and the servos want 8.4. The solution is a UBEC, a standalone power supply, on which I can choose to run 5.2, 6, 7.4, or 8.4 volts. Depending on the torque I end up requiring, this could be good to help me save some current. The current plan is to run wires off of my main battery wire to this secondary power supply.

Then, that just leaves the PWM signal out to the servos from our flight computer. What I chose to do may be slightly overkill; however, I don't want to play fate and hope the 5-8.4v servo will accept a 3.3v signal. So, I added a [SN74AHCT125DGVR](https://www.ti.com/lit/ds/symlink/sn74ahct125.pdf?HQS=dis-dk-null-digikeymode-dsf-pf-null-wwe&ts=1797933464537&ref_url=https%253A%252F%252Fgns-ic.com%252F) to the schematic to step up my 3.3v logic to 5v logic. Here is what that circuit looks like:

![](https://fabricate.hackclub-assets.com/026a45339df30cde0acbf9cd11e90b390d9579074a05484f5f50ad4d7f04c3e1/image-png/5vSignalConverter.png)

Note also that the 1x1 PWM pins are in this part of the schematic along the bottom.

Of course, this creates a new problem. The signal logic converter needs a 5v source - something I dont have, because the rest of everything runs on 3.3. That's where a (NCP718 voltage regulator)[https://www.onsemi.com/pdf/datasheet/ncp718-d.pdf] comes in. I branch this from the input voltage, and with very minimal circuitry, it will output a steady 5v signal:

![](https://fabricate.hackclub-assets.com/82dbbc1ff0bd8073a62569643c8ae0eb46d1c7ce4a1f912eedc680ee4be7ff2c/image-png/LinearRegulator.png)

With those added, I'm coming close to the end of this schematic. Here is the full progress so far:

![](https://fabricate.hackclub-assets.com/1a655b1edaa6daeac2d2304433b8e78a22061bb0e54aa3df1f59444071fefc6e/image-png/FullSchematic.png)

**Total Time Spent: 2 Hours**

## January 1, 2027: Finishing the Schematic & CAD Updates

Happy New Year! Today, I finished up the schematic, and there was only one piece left: I plan to control my coaxial motor with a [Hobbywing Skywalker V2 30A](https://manuals.plus/asin/B0CCZTGTGV). Since I'm controlling this from the PCB, I'll be using PWM. The ESC accepts a 3.3v signal, so no conversion was needed. Running a resistor to prevent damaging spikes and ground to a 3-pin DuPont connector gives us a simple addition for control: 

![](https://fabricate.hackclub-assets.com/b26ffdad6448ef8b73f5969a533725464640c2d285b499f03b2a22f8fc578a3e/image-png/ESCSchem.png)

Wrapping up the schematic, it was time to correct all the errors with the wiring checker built into KiCad. Most were the same, that being **" pins of power type power output and power output are connected"**. The checker was unhappy that I had connected several VSS pins "together" using ground. Because this is really what I *should* be doing, I went in and changed the VSS pin types from "Power Output" to "Passive".

![](https://fabricate.hackclub-assets.com/c00f6a81f2bad8f52b98fd67255c6fea683d02e416c8ce096e9bec650aef7c01/image-png/pinEditing.png)

After that, we were passing all the checks. Now I'm really ready to move on to PCB.

The last piece of today was in CAD. I realized my coaxial motor has a removable "cage" which elevated the mounting holes past the interior motor. By unscrewing this cage, I plan to mount the motor directly by its central mounting holes, embedding the interior motor inside the 3d-printed tube, in order to move my center of gravity closer to my axis of rotation. Here's what that looks like:

![](https://fabricate.hackclub-assets.com/c3f4673eb2213881705d739b60f1346192f030aa1bac3b5fbb6ec1b808254d19/image-png/ShortMotorCAD.png)

The year is looking bright for George. Looking forward to continuing my work!

**Total Time Spent: 2 Hours**