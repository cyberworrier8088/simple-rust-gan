use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap, linear, loss};
use flate2::read::GzDecoder;
use image::{GrayImage, Luma};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

const IMAGE_SIDE: usize = 28;
const IMAGE_PIXELS: usize = IMAGE_SIDE * IMAGE_SIDE;
const LATENT_DIM: usize = 128;
const SAMPLE_GRID_ROWS: usize = 8;
const SAMPLE_GRID_COLS: usize = 8;
const MNIST_IMAGES_URL: &str =
    "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz";

fn main() -> Result<()> {
    let config = Config::from_env();
    fs::create_dir_all(&config.output_dir)
        .with_context(|| format!("creating {}", config.output_dir.display()))?;

    let device = select_device(config.use_gpu)?;
    println!("training on device: {:?}", device);

    let dataset = MnistDataset::load(&config.data_dir, &device)?;
    println!(
        "loaded {} images from {}",
        dataset.len(),
        config.data_dir.display()
    );

    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut gan = Gan::new(&device, &config)?;
    let fixed_noise = sample_noise_normal(config.preview_samples, LATENT_DIM, &device, &mut rng)?;

    for epoch in 0..config.epochs {
        let metrics = train_epoch(&mut gan, &dataset, &config, epoch, &mut rng)?;

        if (epoch + 1) % config.preview_interval == 0 || epoch + 1 == config.epochs {
            let samples = gan
                .generator
                .forward(&fixed_noise)?
                .to_device(&Device::Cpu)?;
            let sample_path = config
                .output_dir
                .join(format!("epoch_{:03}.png", epoch + 1));
            save_preview_grid(&samples, SAMPLE_GRID_ROWS, SAMPLE_GRID_COLS, &sample_path)?;
            println!(
                "epoch {:03}/{:03} | d_loss {:.4} | g_loss {:.4} | fm_loss {:.4} | noise {:.4} | flip {:.3} | saved {}",
                epoch + 1,
                config.epochs,
                metrics.d_loss,
                metrics.g_loss,
                metrics.fm_loss,
                metrics.input_noise_std,
                metrics.label_flip_prob,
                sample_path.display()
            );
        } else {
            println!(
                "epoch {:03}/{:03} | d_loss {:.4} | g_loss {:.4} | fm_loss {:.4} | noise {:.4} | flip {:.3}",
                epoch + 1,
                config.epochs,
                metrics.d_loss,
                metrics.g_loss,
                metrics.fm_loss,
                metrics.input_noise_std,
                metrics.label_flip_prob,
            );
        }
    }

    Ok(())
}

#[derive(Clone, Debug)]
struct Config {
    data_dir: PathBuf,
    output_dir: PathBuf,
    epochs: usize,
    batch_size: usize,
    g_learning_rate: f64,
    d_learning_rate: f64,
    seed: u64,
    use_gpu: bool,
    preview_samples: usize,
    preview_interval: usize,
    label_smoothing: f32,
    noise_std_start: f32,
    noise_std_end: f32,
    label_flip_start: f32,
    label_flip_end: f32,
    discriminator_steps: usize,
    feature_match_weight: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from("data/mnist"),
            output_dir: PathBuf::from("outputs"),
            epochs: 40,
            batch_size: 160,
            g_learning_rate: 2.0e-4,
            d_learning_rate: 1.5e-4,
            seed: 42,
            use_gpu: true,
            preview_samples: SAMPLE_GRID_ROWS * SAMPLE_GRID_COLS,
            preview_interval: 1,
            label_smoothing: 0.1,
            noise_std_start: 0.12,
            noise_std_end: 0.01,
            label_flip_start: 0.08,
            label_flip_end: 0.0,
            discriminator_steps: 2,
            feature_match_weight: 0.08,
        }
    }
}

impl Config {
    fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(value) = std::env::var("GAN_DATA_DIR") {
            cfg.data_dir = PathBuf::from(value);
        }
        if let Ok(value) = std::env::var("GAN_OUTPUT_DIR") {
            cfg.output_dir = PathBuf::from(value);
        }
        if let Ok(value) = std::env::var("GAN_EPOCHS") {
            cfg.epochs = value.parse().unwrap_or(cfg.epochs);
        }
        if let Ok(value) = std::env::var("GAN_BATCH_SIZE") {
            cfg.batch_size = value.parse().unwrap_or(cfg.batch_size);
        }
        if let Ok(value) = std::env::var("GAN_LR") {
            let lr = value.parse().unwrap_or(cfg.g_learning_rate);
            cfg.g_learning_rate = lr;
            cfg.d_learning_rate = lr;
        }
        if let Ok(value) = std::env::var("GAN_G_LR") {
            cfg.g_learning_rate = value.parse().unwrap_or(cfg.g_learning_rate);
        }
        if let Ok(value) = std::env::var("GAN_D_LR") {
            cfg.d_learning_rate = value.parse().unwrap_or(cfg.d_learning_rate);
        }
        if let Ok(value) = std::env::var("GAN_PREVIEW_INTERVAL") {
            cfg.preview_interval = value.parse().unwrap_or(cfg.preview_interval).max(1);
        }
        if let Ok(value) = std::env::var("GAN_DISCRIMINATOR_STEPS") {
            cfg.discriminator_steps = value.parse().unwrap_or(cfg.discriminator_steps).max(1);
        }
        if let Ok(value) = std::env::var("GAN_FEATURE_MATCH_WEIGHT") {
            cfg.feature_match_weight = value.parse().unwrap_or(cfg.feature_match_weight);
        }
        if let Ok(value) = std::env::var("GAN_SEED") {
            cfg.seed = value.parse().unwrap_or(cfg.seed);
        }
        if let Ok(value) = std::env::var("GAN_USE_GPU") {
            cfg.use_gpu = !matches!(value.as_str(), "0" | "false" | "False");
        }
        cfg
    }
}

fn select_device(use_gpu: bool) -> Result<Device> {
    if use_gpu {
        #[cfg(feature = "cuda")]
        {
            if let Ok(device) = Device::new_cuda(0) {
                return Ok(device);
            }
        }
    }
    Ok(Device::Cpu)
}

struct MnistDataset {
    images: Tensor,
    len: usize,
}

impl MnistDataset {
    fn load(dir: &Path, device: &Device) -> Result<Self> {
        let image_path = dir.join("train-images-idx3-ubyte.gz");
        if !image_path.exists() {
            download_mnist_images(&image_path)?;
        }

        let raw = read_idx_images(&image_path)?;
        let len = raw.len() / IMAGE_PIXELS;
        let normalized: Vec<f32> = raw
            .into_iter()
            .map(|v| (f32::from(v) / 127.5) - 1.0)
            .collect();
        let images = Tensor::from_vec(normalized, (len, IMAGE_PIXELS), device)?;
        Ok(Self { images, len })
    }

    fn len(&self) -> usize {
        self.len
    }
}

fn download_mnist_images(path: &Path) -> Result<()> {
    fs::create_dir_all(
        path.parent()
            .context("dataset path does not have a parent directory")?,
    )?;

    println!(
        "dataset not found, downloading MNIST images from {}",
        MNIST_IMAGES_URL
    );
    let response = ureq::get(MNIST_IMAGES_URL)
        .call()
        .with_context(|| format!("downloading dataset from {}", MNIST_IMAGES_URL))?;
    let mut reader = response.into_reader();
    let mut file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    std::io::copy(&mut reader, &mut file).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

fn read_idx_images(path: &Path) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut reader = BufReader::new(GzDecoder::new(file));
    let mut header = [0u8; 16];
    reader.read_exact(&mut header)?;

    let magic = u32::from_be_bytes(header[0..4].try_into().unwrap());
    let count = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
    let rows = u32::from_be_bytes(header[8..12].try_into().unwrap()) as usize;
    let cols = u32::from_be_bytes(header[12..16].try_into().unwrap()) as usize;

    if magic != 2051 {
        bail!("unexpected IDX image magic number: {}", magic);
    }
    if rows != IMAGE_SIDE || cols != IMAGE_SIDE {
        bail!("expected 28x28 images, found {}x{}", rows, cols);
    }

    let mut images = vec![0u8; count * rows * cols];
    reader.read_exact(&mut images)?;
    Ok(images)
}

struct Generator {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
    fc4: Linear,
}

impl Generator {
    fn new(vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            fc1: linear(LATENT_DIM, 256, vb.pp("fc1"))?,
            fc2: linear(256, 512, vb.pp("fc2"))?,
            fc3: linear(512, 1024, vb.pp("fc3"))?,
            fc4: linear(1024, IMAGE_PIXELS, vb.pp("fc4"))?,
        })
    }

    fn forward(&self, z: &Tensor) -> Result<Tensor> {
        let x = relu_norm(&self.fc1.forward(z)?)?;
        let x = relu_norm(&self.fc2.forward(&x)?)?;
        let x = relu_norm(&self.fc3.forward(&x)?)?;
        Ok(self.fc4.forward(&x)?.tanh()?)
    }
}

struct Discriminator {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
    fc4: Linear,
}

impl Discriminator {
    fn new(vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            fc1: linear(IMAGE_PIXELS + 1, 1024, vb.pp("fc1"))?,
            fc2: linear(1024, 512, vb.pp("fc2"))?,
            fc3: linear(512, 256, vb.pp("fc3"))?,
            fc4: linear(256, 1, vb.pp("fc4"))?,
        })
    }

    fn forward_with_features(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let x = append_minibatch_stddev(x)?;
        let h1 = leaky_relu(&self.fc1.forward(&x)?, 0.2)?;
        let h2 = leaky_relu(&self.fc2.forward(&h1)?, 0.2)?;
        let features = leaky_relu(&self.fc3.forward(&h2)?, 0.2)?;
        let logits = self.fc4.forward(&features)?;
        Ok((logits, features))
    }
}

struct Gan {
    generator: Generator,
    discriminator: Discriminator,
    g_opt: AdamW,
    d_opt: AdamW,
}

impl Gan {
    fn new(device: &Device, config: &Config) -> Result<Self> {
        let generator_vm = VarMap::new();
        let discriminator_vm = VarMap::new();

        let generator = Generator::new(VarBuilder::from_varmap(&generator_vm, DType::F32, device))?;
        let discriminator = Discriminator::new(VarBuilder::from_varmap(
            &discriminator_vm,
            DType::F32,
            device,
        ))?;

        let g_adam = ParamsAdamW {
            lr: config.g_learning_rate,
            beta1: 0.5,
            beta2: 0.999,
            weight_decay: 1e-5,
            eps: 1e-8,
        };
        let d_adam = ParamsAdamW {
            lr: config.d_learning_rate,
            beta1: 0.5,
            beta2: 0.999,
            weight_decay: 2e-5,
            eps: 1e-8,
        };

        let g_opt = AdamW::new(generator_vm.all_vars(), g_adam)?;
        let d_opt = AdamW::new(discriminator_vm.all_vars(), d_adam)?;

        Ok(Self {
            generator,
            discriminator,
            g_opt,
            d_opt,
        })
    }
}

#[derive(Default)]
struct EpochMetrics {
    d_loss: f32,
    g_loss: f32,
    fm_loss: f32,
    input_noise_std: f32,
    label_flip_prob: f32,
}

fn train_epoch(
    gan: &mut Gan,
    dataset: &MnistDataset,
    config: &Config,
    epoch: usize,
    rng: &mut StdRng,
) -> Result<EpochMetrics> {
    let device = dataset.images.device();
    let mut indices: Vec<usize> = (0..dataset.len()).collect();
    indices.shuffle(rng);

    let schedule_t = if config.epochs <= 1 {
        1.0
    } else {
        epoch as f32 / (config.epochs.saturating_sub(1)) as f32
    };
    let input_noise_std =
        config.noise_std_start + (config.noise_std_end - config.noise_std_start) * schedule_t;
    let label_flip_prob =
        config.label_flip_start + (config.label_flip_end - config.label_flip_start) * schedule_t;

    let mut d_total = 0.0f32;
    let mut g_total = 0.0f32;
    let mut fm_total = 0.0f32;
    let mut batches = 0usize;

    for batch in indices.chunks(config.batch_size) {
        if batch.len() < 4 {
            continue;
        }

        let real_clean = select_rows(&dataset.images, batch)?;

        for _ in 0..config.discriminator_steps {
            let real = add_instance_noise(&real_clean, input_noise_std, device, rng)?;
            let noise = sample_noise_normal(batch.len(), LATENT_DIM, device, rng)?;
            let fake = gan.generator.forward(&noise)?;
            let fake_noisy = add_instance_noise(&fake.detach(), input_noise_std, device, rng)?;

            let (real_logits, _) = gan.discriminator.forward_with_features(&real)?;
            let (fake_logits, _) = gan.discriminator.forward_with_features(&fake_noisy)?;

            let real_targets = smooth_targets(
                batch.len(),
                1.0 - config.label_smoothing,
                config.label_smoothing * 0.5,
                label_flip_prob,
                device,
                rng,
            )?;
            let fake_targets = smooth_targets(
                batch.len(),
                0.0,
                config.label_smoothing * 0.35,
                label_flip_prob,
                device,
                rng,
            )?;

            let real_loss = loss::binary_cross_entropy_with_logit(&real_logits, &real_targets)?;
            let fake_loss = loss::binary_cross_entropy_with_logit(&fake_logits, &fake_targets)?;
            let d_loss = ((&real_loss + &fake_loss)? / 2.0)?;
            gan.d_opt.backward_step(&d_loss)?;
            d_total += d_loss.to_scalar::<f32>()?;
        }

        let noise = sample_noise_normal(batch.len(), LATENT_DIM, device, rng)?;
        let fake = gan.generator.forward(&noise)?;
        let fake_noisy = add_instance_noise(&fake, input_noise_std * 0.5, device, rng)?;

        let (fake_logits, fake_features) = gan.discriminator.forward_with_features(&fake_noisy)?;
        let (_, real_features) = gan
            .discriminator
            .forward_with_features(&real_clean.detach())?;

        let generator_targets = Tensor::ones(fake_logits.shape(), DType::F32, device)?;
        let adversarial_loss =
            loss::binary_cross_entropy_with_logit(&fake_logits, &generator_targets)?;

        let real_feature_mean = mean_keep_batch_removed(&real_features)?;
        let fake_feature_mean = mean_keep_batch_removed(&fake_features)?;
        let feature_matching_loss = (&real_feature_mean - &fake_feature_mean)?
            .abs()?
            .mean_all()?;

        let g_loss =
            (&adversarial_loss + &(&feature_matching_loss * config.feature_match_weight)?)?;
        gan.g_opt.backward_step(&g_loss)?;

        g_total += adversarial_loss.to_scalar::<f32>()?;
        fm_total += feature_matching_loss.to_scalar::<f32>()?;
        batches += 1;
    }

    if batches == 0 {
        bail!("no batches were produced; dataset may be empty");
    }

    Ok(EpochMetrics {
        d_loss: d_total / (batches * config.discriminator_steps) as f32,
        g_loss: g_total / batches as f32,
        fm_loss: fm_total / batches as f32,
        input_noise_std,
        label_flip_prob,
    })
}

fn select_rows(images: &Tensor, batch: &[usize]) -> Result<Tensor> {
    let index_values: Vec<u32> = batch.iter().map(|&i| i as u32).collect();
    let index = Tensor::from_vec(index_values, batch.len(), images.device())?;
    Ok(images.index_select(&index, 0)?)
}

fn sample_noise_normal(
    batch_size: usize,
    latent_dim: usize,
    device: &Device,
    rng: &mut StdRng,
) -> Result<Tensor> {
    let values: Vec<f32> = (0..batch_size * latent_dim)
        .map(|_| gaussian_sample(rng))
        .collect();
    Ok(Tensor::from_vec(values, (batch_size, latent_dim), device)?)
}

fn gaussian_sample(rng: &mut StdRng) -> f32 {
    let u1 = rng.gen_range(f32::EPSILON..1.0);
    let u2 = rng.gen_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

fn add_instance_noise(
    input: &Tensor,
    stddev: f32,
    device: &Device,
    rng: &mut StdRng,
) -> Result<Tensor> {
    if stddev <= 0.0 {
        return Ok(input.clone());
    }

    let noise: Vec<f32> = (0..input.elem_count())
        .map(|_| gaussian_sample(rng) * stddev)
        .collect();
    let noise = Tensor::from_vec(noise, input.shape().clone(), device)?;
    Ok((input + noise)?.clamp(-1.0, 1.0)?)
}

fn smooth_targets(
    batch_size: usize,
    base: f32,
    jitter: f32,
    flip_prob: f32,
    device: &Device,
    rng: &mut StdRng,
) -> Result<Tensor> {
    let values: Vec<f32> = (0..batch_size)
        .map(|_| {
            let low = (base - jitter).clamp(0.0, 1.0);
            let high = (base + jitter).clamp(0.0, 1.0);
            let mut value = rng.gen_range(low..=high);
            if rng.gen_bool(f64::from(flip_prob.clamp(0.0, 0.49))) {
                value = 1.0 - value;
            }
            value
        })
        .collect();
    Ok(Tensor::from_vec(values, (batch_size, 1), device)?)
}

fn relu_norm(input: &Tensor) -> Result<Tensor> {
    let activated = input.relu()?;
    pixel_norm(&activated)
}

fn pixel_norm(input: &Tensor) -> Result<Tensor> {
    let squared = input.sqr()?;
    let mean_sq = squared.mean_keepdim(1)?;
    let denom = (mean_sq + 1e-8)?.sqrt()?;
    Ok(input.broadcast_div(&denom)?)
}

fn leaky_relu(input: &Tensor, negative_slope: f64) -> Result<Tensor> {
    let scaled = (input * negative_slope)?;
    Ok(input.maximum(&scaled)?)
}

fn append_minibatch_stddev(input: &Tensor) -> Result<Tensor> {
    let batch_size = input.dims2()?.0;
    let batch_mean = input.mean_keepdim(0)?;
    let centered = input.broadcast_sub(&batch_mean)?;
    let variance = centered.sqr()?.mean_keepdim(0)?;
    let std_map = (variance + 1e-8)?.sqrt()?;
    let std_scalar = std_map.mean_all()?;
    let repeated = std_scalar.broadcast_as((batch_size, 1))?;
    Ok(Tensor::cat(&[input, &repeated], 1)?)
}

fn mean_keep_batch_removed(input: &Tensor) -> Result<Tensor> {
    Ok(input.mean(0)?)
}

fn save_preview_grid(samples: &Tensor, rows: usize, cols: usize, path: &Path) -> Result<()> {
    let samples = samples.to_dtype(DType::F32)?;
    let flat = samples.flatten_all()?.to_vec1::<f32>()?;
    let mut image = GrayImage::new((cols * IMAGE_SIDE) as u32, (rows * IMAGE_SIDE) as u32);

    for sample_idx in 0..(rows * cols) {
        let offset = sample_idx * IMAGE_PIXELS;
        if offset + IMAGE_PIXELS > flat.len() {
            break;
        }

        let tile_x = (sample_idx % cols) * IMAGE_SIDE;
        let tile_y = (sample_idx / cols) * IMAGE_SIDE;
        for y in 0..IMAGE_SIDE {
            for x in 0..IMAGE_SIDE {
                let v = flat[offset + y * IMAGE_SIDE + x];
                let pixel = (((v + 1.0) * 0.5) * 255.0).clamp(0.0, 255.0) as u8;
                image.put_pixel((tile_x + x) as u32, (tile_y + y) as u32, Luma([pixel]));
            }
        }
    }

    image
        .save(path)
        .with_context(|| format!("saving preview grid to {}", path.display()))
}
