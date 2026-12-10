import jax
import jax.numpy as jnp

def int8_quantized_matmul(x: jax.Array, w: jax.Array) -> dict:
    """
    Returns a dict with int8 w_q (D_in, D_out), float32 w_scales (D_out,), int8 x_q (B, D_in), float32 x_scales (B,) and float32 y (B, D_out).
    """

    #weight quantization
    w_absmax=jnp.max(jnp.abs(w),axis=0)
    w_scales=jnp.where(w_absmax==0,1,w_absmax/127.0)#if a row is zero to manage that
    w_q=jnp.clip(jnp.round(w/w_scales[None,:]),-127,127).astype(jnp.int8)

    #activation quantization
    x_absmax=jnp.max(jnp.abs(x),axis=1)
    x_scales=jnp.where(x_absmax==0,1,x_absmax/127.0)#if a row is zero to manage that
    x_q=jnp.clip(jnp.round(x/x_scales[:,None]),-127,127).astype(jnp.int8)

    #int8 multiplication and int32 accumulation
    a=jnp.matmul(x_q,w_q,preferred_element_type=jnp.int32)

    #covertion into float32
    a_float=a.astype(jnp.float32)

    #dequantization and scale broadcasting
    y=(a_float*x_scales[:,None]*w_scales[None,:])

    return {
        "w_q": w_q,
        "w_scales": w_scales,
        "x_q": x_q,
        "x_scales": x_scales,
        "y": y
    }
