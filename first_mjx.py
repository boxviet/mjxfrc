import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

xml = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <body name="robot">
      <joint name="x" type="slide" axis="1 0 0" damping="1"/>
      <geom type="box" size="0.30 0.30 0.15" mass="50"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="x"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
mjx_model = mjx.put_model(model)
initial_state = mjx.make_data(mjx_model)


def step(state, force):
    state = state.replace(ctrl=jnp.reshape(force, (1,)))
    return mjx.step(mjx_model, state)


def rollout(force):
    def advance(state, _):
        return step(state, force), None

    final_state, _ = jax.lax.scan(advance, initial_state, None, length=100)
    return final_state.qpos[0]


run_one = jax.jit(rollout)
run_batch = jax.jit(jax.vmap(rollout))

print("Position after one 10 ms step:", step(initial_state, 50.0).qpos[0])
print("Position after one second:", run_one(50.0))
positions = run_batch(jnp.array([-50., 0., 25., 50.]))
print("Four independent simulations:", positions)
print("Simulation device:", positions.device)