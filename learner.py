"""SFT and SAC gradient updates for the shared temporal encoder."""
from functools import partial

from flax import struct
import jax
import jax.numpy as jnp
import optax

from networks import IMAGE_KEYS, Model, log_probability, training_action

MODEL = Model()
ADAM = optax.adam(3e-4)


@struct.dataclass
class Learner:
    params: dict
    target: dict
    optimizers: dict
    key: jax.Array


def create_learner(params, key):
    return Learner(params, params,
                   {name: ADAM.init(params) for name in ("actor", "critic", "temperature")}, key)


@jax.jit
def sft_step(params, optimizer, observations, actions, key):
    def loss(candidate):
        mean, std = MODEL.apply({"params": candidate}, observations, train=True,
                                train_encoder=True, method=MODEL.actor, rngs={"dropout": key})
        return -log_probability(mean, std, actions).mean()

    value, gradient = jax.value_and_grad(loss)(params)
    updates, optimizer = ADAM.update(gradient, optimizer, params)
    return optax.apply_updates(params, updates), optimizer, value


def augment(observations, key):
    keys = jax.random.split(key, observations["state"].shape[0])

    def crop(history, sample_key):
        offset = jax.random.randint(sample_key, (2,), 0, 9)
        padded = jnp.pad(history, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="edge")
        return jax.lax.dynamic_slice(padded, (0, offset[0], offset[1], 0), history.shape)

    return {**observations,
            **{name: jax.vmap(crop)(observations[name], keys) for name in IMAGE_KEYS}}


@partial(jax.jit, static_argnames=("critic_only", "freeze_encoder"))
def sac_step(learner, batch, critic_only=False, freeze_encoder=False):
    params = learner.params
    next_key, crop_key, next_crop_key, target_key, actor_key, temperature_key = jax.random.split(learner.key, 6)
    obs = augment(batch["observations"], crop_key)
    next_obs = augment(batch["next_observations"], next_crop_key)
    next_mean, next_std = MODEL.apply({"params": params}, next_obs, method=MODEL.actor)
    next_action, _ = training_action(next_mean, next_std, target_key)
    next_q = MODEL.apply({"params": learner.target}, next_obs, next_action, method=MODEL.critic)
    target = batch["rewards"] + 0.98 * batch["masks"] * next_q.min(axis=0)

    def critic_loss(candidate):
        predicted = MODEL.apply({"params": candidate}, obs, batch["actions"],
                                freeze_encoder=freeze_encoder, method=MODEL.critic)
        return jnp.mean((predicted - target[None])**2)

    critic_value, gradient = jax.value_and_grad(critic_loss)(params)
    updates, critic_optimizer = ADAM.update(gradient, learner.optimizers["critic"], params)
    if freeze_encoder:
        updates = {**updates, "encoder": jax.tree_util.tree_map(jnp.zeros_like, updates["encoder"])}
    optimizers = {**learner.optimizers, "critic": critic_optimizer}
    metrics = {"critic_loss": critic_value}

    if not critic_only:
        actor_key, dropout_key = jax.random.split(actor_key)
        temperature = MODEL.apply({"params": params}, method=MODEL.temperature)

        def actor_loss(candidate):
            mean, std = MODEL.apply({"params": candidate}, obs, train=True, method=MODEL.actor,
                                    rngs={"dropout": dropout_key})
            actions, log_prob = training_action(mean, std, actor_key)
            values = MODEL.apply({"params": params}, obs, actions, method=MODEL.critic)
            return jnp.mean(temperature * log_prob - values.mean(axis=0))

        actor_value, actor_gradient = jax.value_and_grad(actor_loss)(params)
        actor_updates, optimizers["actor"] = ADAM.update(actor_gradient, learner.optimizers["actor"], params)
        updates = jax.tree_util.tree_map(jnp.add, updates, actor_updates)
        _, next_log_prob = training_action(next_mean, next_std, temperature_key)

        def temperature_loss(candidate):
            alpha = MODEL.apply({"params": candidate}, method=MODEL.temperature)
            return alpha * (-next_log_prob.mean() + 3.5)

        alpha_value, alpha_gradient = jax.value_and_grad(temperature_loss)(params)
        alpha_updates, optimizers["temperature"] = ADAM.update(
            alpha_gradient, learner.optimizers["temperature"], params)
        updates = jax.tree_util.tree_map(jnp.add, updates, alpha_updates)
        metrics.update(actor_loss=actor_value, temperature_loss=alpha_value, temperature=temperature)

    params = optax.apply_updates(params, updates)
    target_params = optax.incremental_update(params, learner.target, 0.005)
    return learner.replace(params=params, target=target_params, optimizers=optimizers, key=next_key), metrics
