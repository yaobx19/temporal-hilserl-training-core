"""Training networks adapted from the temporal HIL-SERL experiment."""
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp

IMAGE_KEYS = ("cam_high", "cam_front", "cam_side")
INITIALIZER = nn.initializers.xavier_uniform()


class ResNetBlock(nn.Module):
    filters: int
    strides: tuple

    @nn.compact
    def __call__(self, x):
        conv = partial(nn.Conv, use_bias=False,
                       kernel_init=nn.initializers.kaiming_normal())
        norm = partial(nn.GroupNorm, num_groups=4, epsilon=1e-5)
        residual = x
        x = nn.relu(norm(name="MyGroupNorm_0")(conv(self.filters, (3, 3), self.strides)(x)))
        x = norm(name="MyGroupNorm_1")(conv(self.filters, (3, 3))(x))
        if residual.shape != x.shape:
            residual = conv(self.filters, (1, 1), self.strides, name="conv_proj")(residual)
            residual = norm(name="norm_proj")(residual)
        return nn.relu(x + residual)


class ResNet10(nn.Module):
    @nn.compact
    def __call__(self, images):
        mean = jnp.array([0.485, 0.456, 0.406])
        scale = jnp.array([0.229, 0.224, 0.225])
        x = (images.astype(jnp.float32) / 255.0 - mean) / scale
        x = nn.Conv(64, (7, 7), (2, 2), padding=((3, 3), (3, 3)),
                    use_bias=False, kernel_init=nn.initializers.kaiming_normal(),
                    name="conv_init")(x)
        x = nn.relu(nn.GroupNorm(num_groups=4, epsilon=1e-5, name="norm_init")(x))
        x = nn.max_pool(x, (3, 3), strides=(2, 2), padding="SAME")
        for stage in range(4):
            x = ResNetBlock(64 * 2**stage, (1, 1) if stage == 0 else (2, 2))(x)
        return jax.lax.stop_gradient(x)


class ImageProjection(nn.Module):
    @nn.compact
    def __call__(self, features, train):
        height, width, channels = features.shape[-3:]
        kernel = self.param("spatial_kernel", nn.initializers.lecun_normal(),
                            (height, width, channels, 8))
        x = jnp.einsum("bhwc,hwcf->bcf", features, kernel).reshape(features.shape[0], -1)
        x = nn.Dropout(0.1)(x, deterministic=not train)
        return nn.tanh(nn.LayerNorm()(nn.Dense(256)(x)))


class MultiScaleTCN8(nn.Module):
    @nn.compact
    def __call__(self, history):
        assert history.shape[-2] == 8
        branches = []
        for kernel in (2, 3, 8):
            x = nn.Conv(32, (kernel,), padding="VALID", name=f"conv_{kernel}")(history)
            x = nn.relu(x).swapaxes(-1, -2)
            branches.append(x.reshape(*x.shape[:-2], -1))
        x = jnp.concatenate(branches, axis=-1)
        assert x.shape[-1] == 448
        return nn.relu(nn.LayerNorm(epsilon=1e-5)(nn.Dense(128)(x)))


class Encoder(nn.Module):
    def setup(self):
        self.backbone = ResNet10()
        self.projections = [ImageProjection(name=key) for key in IMAGE_KEYS]
        self.tcn = MultiScaleTCN8()

    def __call__(self, observations, train=False, stop_image_gradient=False):
        frames = []
        for key, projection in zip(IMAGE_KEYS, self.projections):
            images = observations[key]
            features = self.backbone(images.reshape(-1, *images.shape[-3:]))
            features = projection(features, train)
            if stop_image_gradient:
                features = jax.lax.stop_gradient(features)
            frames.append(features.reshape(*images.shape[:-3], 256))
        frames = jnp.concatenate([*frames, observations["state"]], axis=-1)
        return jnp.concatenate([self.tcn(frames), frames[:, -1]], axis=-1)


class MLP(nn.Module):
    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = nn.Dense(256, kernel_init=INITIALIZER)(x)
            x = nn.tanh(nn.LayerNorm()(x))
        return x


class Actor(nn.Module):
    @nn.compact
    def __call__(self, features):
        x = MLP()(features)
        mean = nn.Dense(7, kernel_init=INITIALIZER)(x)
        std = jnp.clip(jnp.exp(nn.Dense(7, kernel_init=INITIALIZER)(x)), 1e-5, 5.0)
        return mean, std


class Critic(nn.Module):
    @nn.compact
    def __call__(self, features, actions):
        x = MLP()(jnp.concatenate([features, actions], axis=-1))
        return nn.Dense(1, kernel_init=INITIALIZER)(x).squeeze(-1)


class Model(nn.Module):
    def setup(self):
        self.encoder = Encoder()
        self.actor_head = Actor()
        self.critics = [Critic(name=f"q{index}") for index in range(2)]
        self.raw_temperature = self.param("raw_temperature", lambda key: jnp.log(jnp.expm1(0.01)))

    def actor(self, observations, train=False, train_encoder=False, freeze_encoder=False):
        features = self.encoder(observations, train, not train_encoder)
        if freeze_encoder:
            features = jax.lax.stop_gradient(features)
        return self.actor_head(features)

    def critic(self, observations, actions, freeze_encoder=False):
        features = self.encoder(observations)
        if freeze_encoder:
            features = jax.lax.stop_gradient(features)
        return jnp.stack([critic(features, actions) for critic in self.critics])

    def temperature(self):
        return nn.softplus(self.raw_temperature)

    def __call__(self, observations, actions):
        return self.actor(observations), self.critic(observations, actions), self.temperature()


def log_probability(mean, std, actions):
    actions = jnp.clip(actions, -1 + 1e-5, 1 - 1e-5)
    raw = jnp.arctanh(actions)
    normal = -0.5 * ((raw - mean) / std)**2 - jnp.log(std) - 0.5 * jnp.log(2 * jnp.pi)
    return (normal - jnp.log1p(-actions**2)).sum(axis=-1)


def training_action(mean, std, key):
    raw = mean + std * jax.random.normal(key, mean.shape)
    normal = -0.5 * ((raw - mean) / std)**2 - jnp.log(std) - 0.5 * jnp.log(2 * jnp.pi)
    log_jacobian = 2 * (jnp.log(2.0) - raw - nn.softplus(-2 * raw))
    return jnp.tanh(raw), (normal - log_jacobian).sum(axis=-1)
