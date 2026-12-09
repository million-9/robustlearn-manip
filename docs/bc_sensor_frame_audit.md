# BC Sensor-Frame Provenance Audit

Issue: #124

## Historical source revisions

- 815a12373e455b3040b1e5c7839aa2b53a2b3e07
- e2c9a265766cdeffb95f092c8a9a4cb6ea035abb

Both revisions are identified in the frozen v0.1 manifest.

## Scripted demonstrations

Historical implementation:

    ros2_ws/src/robustlearn_control/scripts/local_insertion_expert.py

Lines 792-808 construct world-oriented force and torque
using the wrist rotation matrix from shadow kinematics.

Lines 968-979 record receptacle-center minus peg-tip position
and concatenate the transformed force and torque.

The scripted demonstration recorder preserves these
provided observations without an additional transformation.

## Teleoperation demonstrations

Historical implementation:

    robustlearn/teleop_demo_collection.py

Lines 327-340 construct relative position and rotate force
and torque into world-oriented coordinates.

Lines 351-355 preserve the relative position, transformed
wrench and submitted absolute joint targets.

## Current BC runtime

    robustlearn/bc_sim_adapter.py

The runtime adapter obtains the wrist site's orientation
from live MuJoCo site_xmat.

It applies the same rotation convention to force and torque
and uses the same relative-position subtraction direction.

## Supporting evidence

Historical ROS launch tests expect the wrist wrench
message frame identifier to be panda_wrist_ft.

The historical shadow-kinematics implementation obtains
its wrist rotation matrix from MuJoCo site_xmat.

## Conclusion

The intended transformation conventions agree at the
source-code level for the inspected historical revisions.

A simple local-versus-world coordinate convention mismatch
is not supported by the inspected implementations.

This audit does not establish numerical equivalence of
historical and current sensor measurements.

Historical runtime parameters, message synchronization,
filtering, force sign conventions, torque reference points,
controller dynamics and exact simulator configuration
remain incompletely verified.

No historical sensor calibration or synchronized raw
sensor replay is available in this audit.

The frozen dataset and current BC adapter are unchanged.
