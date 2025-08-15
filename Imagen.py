#from ast import Lambda
#from sympy import Lambda
from minimagen.t5 import t5_encode_text

class Imagen(nn.Module):
    def __init__(self, timesteps):

        self.dynamic_thresholding_percentile = 0.9

        # random segments of noise to train the images to
        self.noise_scheduler = GaussianDiffusion(timesteps = timesteps)
        self.text_encoder_name = 't5_small'

        # picks one noise level for the entire image batch
        self.lowres_noise_schedule = GaussianDiffusion(timesteps = timesteps)
        
        self.cond_drop_prob = 0.1

        self.loss_fn = torch.nn.functional.mse__loss

        self.dynamic_thresholding_percentile = 0.9

    def __init__(self, *args, **kwargs):
        self.noise_schedulers = nn.ModuleList([])
        for i in num_unets:
            self.noise_schedulers.append(GaussianDiffusion(timesteps = timesteps))

    def forward(self, images, texts):
        times = self.noise_scheduler.sample_random_times(b, device = device)

        text_embeds, text_masks = t5_encode_text(texts, name = self.text_encoder_name)
        text_embeds, text_masks = map(lambda t: t.to(images.device), (text_embeds, text_masks))

        lowres_cond_img = lowres_aug_times = None
        if exists(prev_image_size):
            lowres_cond_img = resize_image_to(images, prev_image_size, pad_mode = 'reflect')
            lowres_cond_img = resize_image_to(lowres_cond_img, target_image_size, pad_mode = 'reflect')

            lowres_aug_times = self.lowres_noise_schedule.sample_random_times(1, device = device)
            lowres_aug_times = repeat(lowres_aug_times, '1 -> b', b = b)

        images = resize_image_to(images, target_image_size)

    # calculates & returns the loss
    def forward(self, images, texts, unet):
        return self._p_losses(unet, images, times, text_embeds = text_embeds, text_mask = text_masks,
                              lowres_cond_img = lowres_cond_img, lowres_aug_times = lowres_aug_times)
    
    # predicts noise component of the images
    def p_losses(self, x_start, times, lowres_cond_img = None):
        noise = torch.randn_like(x_start)
        x_noisy = self.noise_scheduler.q_sample(x_start = x_start, t = times, noise = noise)

        lowres_cond_img_noisy = None
        if exists(lowres_cond_img):
            lowres_aug_times = default(lowres_aug_times, times)
            lowres_cond_img_noisy = self.lowres_noise_schedule.q_sample(
                x_start = lowres_cond_img, t = lowres_aug_times, noise = torch.randn_like(lowres_cond_img)
            )
    # calculates actual loss between the actual noise that was added & UNet's prediction
    def p_losses(self, x_start, times, lowres_cond_img = None):
        noise = torch.randn_like(x_start)

        x_noisy = self.noise_scheduler.q_sample(x_start = x_start, t = times, noise = noise)

        lowres_cond_img_noisy = None
        if exists(lowres_cond_img):
            lowres_aug_times = default(lowres_aug_times, times)
            lowres_cond_img_noisy = self.lowres_noise_schedule.q_sample(
                x_start = lowres_cond_img, t = lowres_aug_times, noise = torch.randn_like(lowres_cond_img)
            )

    
    def p_losses(self, x_start, times, text_embeds, text_mask, lowres_cond_img = None):
        pred = unet.forward(
            x_noisy, times, text_embeds = text_embeds, text_mask = text_mask, lowres_noise_times = lowres_aug_times, 
            lowres_cond_img = lowres_cond_img_noisy, cond_drop_prob = self.cond_drop_prob,
        )

        return self.loss_fn(pred, noise)
    
    # computes the posterior mean
    def _p_mean_variance(self, unet, x, t, *, noise_scheduler, text_embeds = None, text_mask = None):
        # gets noise prediction from unet
        pred = unet.forward_with_cond_scale(x, t, text_embeds = text_embeds, text_mask = text_mask)

        # calculates noise from starting images
        x_start = noise_scheduler.predict_start_from_noise(x, t=t,
        
        # dynamic threshold
        s = torch.quantile(
            rearrange(x_start, 'b ... -> b (...)').abs(),
            self.dynamic_thresholding_percentile,
            dim = 1
        )

        )

        s.clamp_(min = 1.)
        s = right_pad_dims_to(x_start, s)                           
        x_start = x_start.clamp(-s, s) / s       

        # return forward process posterior           
        return noise_scheduler.q_posterior(x_start = x_start, x_t = x, t = t, t_next = t_next)                                         
       #)
    
    @torch.no_grad()
    def _p_sample(self, unet, x, t, *, text_embeds = None, text_mask = None):
        b, *_, device = *x.shape, x.device

        # parameters for posterior
        model_mean, _, model_log_variance = self._p_mean_variance(unet, x = x, t = t, text_embeds= text_embeds, text_mask = text_mask)

        # calculated noise we will use to calculate the de-noised image
        noise = torch.randn_like(x)

        # de-noising stops when t = 0
        is_last_sampling_timestep = (t == 0)
        nonzero_mask = (1 - is_last_sampling_timestep.float()).reshape(b, * ((1,) * (len(x.shape -1))))

        # returns de-noised image
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise
    
    @torch.no_grad()
    def p_sample_loop(self, unet, shape, *, lowres_cond_img = None, lowres_noise_times = None, noise_scheduler = None, text_embeds = None, text_mask = None):
        device = self.device

        # starting noise images
        img = torch.randn(shape, device = device)

        # sampling timesteps
        batch = shape[0]
        timesteps = noise_scheduler.get_sampling_timesteps(batch, device = device)

        # slightly de-noises an image
        for times in tqdm(timesteps, desc = 'sampling loop time step', total = len(timesteps)):
            img = self.p_sample(
                unet,
                img,
                times,
                text_embeds = text_embeds,
                text_mask = text_mask
            )


        img.clamp_(-1., 1.)
        unnormalise_img = self.unnormalise_img(img)
        return unnormalise_img
    
    @torch.no_grad()
    @eval_decorator
    def sample(self, texts = None, batch_size = 1, cond_scale = 1, lowres_sample_noise_level = None, return_pil_images = False, device = None):
        
        # puts all unets on the same device as imagen
        device = default(device, self.device)
        self.reset_unets_all_one_device(device = device)

        # text embeddings from textual captions
        text_embeds, text_masks = t5_encode_text(texts, name = self.text_encoder_name)
        text_embeds, text_masks = map(Lambda)#(Lambda t: t.to(device), (text_embeds, text_mmasks))

        batch_size = text_embeds.shape[0]
        outputs = None
        is_cuda = next(self.parameters()).is_cuda
        device = next(self.parameters()).device

        lowres_sample_noise_level = default(lowres_sample_noise_level, self.lowres_sample_noise_level)
        
        # iterates through unet
        for unet_number, unet, channel, image_size, noise_scheduler, dynamic_threshold in tqdm(
                zip(range(1, len(self.unets) + 1), self.unets, self.sample_channels,
                    self.image_sizes, self.noise_schedulers, self.dynamic_thresholding)):
            
            context = self.one_unet_in_gpu(unet = unet) if is_cuda else null_context()

            with context:
                lowres_cond_img = lowres_noise_times = None
                shape = (batch_size, channel, image_size, image_size)

                if unet.lowres_cond:
                    lowres_noise_times = self.lowres_noise_schedule.get_times(batch_size, lowres_sample_noise_level, device = device)
                    lowres_cond_img = resize_image_to(img, image_size, pad_mode = 'reflect')
                    lowres_cond_img = self.lowres_noise_schedule.q_sample(x_start = lowres_cond_img, t = lowres_noise_times, noise = torch.randn_like(lowres_cond_img), shape = (batch_size, self.channels, image_size, image_size))

                
                img = self.p_sample_loop(
                    unet,
                    shape,
                    text_embeds = text_embeds,
                    text_mask= text_masks,
                    cond_scale = cond_scale,
                    lowres_cond_img = lowres_cond_img,
                    lowres_noise_times= lowres_noise_times,
                    noise_scheduler= noise_scheduler,
                )

                outputs = img if unet_number == len(self.unets) + 1 else None
        if not return_pil_images:
            return outputs
        
        pil_images = list(map(T.ToPILImage(), img.unbind(dim=0)))

        return pil_images
