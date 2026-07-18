use burn::tensor::{Distribution, Tensor};
use tokio::sync::OnceCell;

static GPU_SETUP: OnceCell<()> = OnceCell::const_new();

async fn fused_chain(n: usize) -> f32 {
    GPU_SETUP
        .get_or_init(|| async {
            og_train::burn_init_setup().await;
        })
        .await;
    let device = Default::default();
    let a: Tensor<2> = Tensor::random([n, 48], Distribution::Uniform(0.1, 1.0), &device);
    let b: Tensor<2> = Tensor::random([n, 48], Distribution::Uniform(0.1, 1.0), &device);
    let c = (a.clone() * b.clone() + 0.5).sqrt() * a + b * 0.1;
    let sum = c.slice([0..1, 0..1]);
    sum.into_data_async()
        .await
        .expect("readback")
        .into_vec::<f32>()
        .expect("f32")[0]
}

#[tokio::test]
#[ignore = "requires a GPU with ~2 GB free VRAM"]
async fn fused_elemwise_below_256mib_per_tensor() {
    let v = fused_chain(1_300_000).await;
    assert!(v.is_finite());
}

#[tokio::test]
#[ignore = "requires a GPU with ~2 GB free VRAM"]
async fn fused_elemwise_above_256mib_per_tensor() {
    let v = fused_chain(1_500_000).await;
    assert!(v.is_finite());
}
