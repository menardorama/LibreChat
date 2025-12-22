const { z } = require('zod');
const axios = require('axios');
const fetch = require('node-fetch');
const { v4: uuidv4 } = require('uuid');
const { Tool } = require('@langchain/core/tools');
const { logger } = require('@librechat/data-schemas');
const { HttpsProxyAgent } = require('https-proxy-agent');
const { FileContext, ContentTypes } = require('librechat-data-provider');

const displayMessage =
  "LiteLLM displayed an image. All generated images are already plainly visible, so don't repeat the descriptions in detail. Do not list download links as they are available in the UI already. The user may download the images by clicking on them, but do not mention anything about downloading to the user.";

/**
 * LiteLLMImage - A tool for generating images using LiteLLM compatible endpoints with Flux2 models
 * This tool connects to a LiteLLM proxy that routes requests to BFL.ml or other compatible services
 */
class LiteLLMImage extends Tool {
  constructor(fields = {}) {
    super();

    /** @type {boolean} Used to initialize the Tool without necessary variables. */
    this.override = fields.override ?? false;

    this.userId = fields.userId;
    this.fileStrategy = fields.fileStrategy;

    /** @type {boolean} **/
    this.isAgent = fields.isAgent;
    this.returnMetadata = fields.returnMetadata ?? false;

    if (fields.processFileURL) {
      /** @type {processFileURL} Necessary for output to contain all image metadata. */
      this.processFileURL = fields.processFileURL.bind(this);
    }

    // Get API configuration from environment variables
    this.apiKey = fields.LITELLM_API_KEY || this.getApiKey();
    this.baseUrl = fields.LITELLM_BASE_URL || this.getBaseUrl();
    this.model = fields.LITELLM_MODEL || process.env.LITELLM_MODEL || 'flux-2-dev';

    this.name = 'litellm-image';
    this.description =
      'Use LiteLLM to generate images from text descriptions. This tool can generate images using various models including Flux2, Z-Image Turbo.';

    this.description_for_model = `// Transform any image description into a detailed, high-quality prompt. Never submit a prompt under 3 sentences. Follow these core rules:
    // 1. ALWAYS enhance basic prompts into 5-10 detailed sentences (e.g., "a cat" becomes: "A close-up photo of a sleek Siamese cat with piercing blue eyes. The cat sits elegantly on a vintage leather armchair, its tail curled gracefully around its paws. Warm afternoon sunlight streams through a nearby window, casting gentle shadows across its face and highlighting the subtle variations in its cream and chocolate-point fur. The background is softly blurred, creating a shallow depth of field that draws attention to the cat's expressive features. The overall composition has a peaceful, contemplative mood with a professional photography style.")
    // 2. Each prompt MUST be 3-6 descriptive sentences minimum, focusing on visual elements: lighting, composition, mood, and style`;

    // Define the schema for structured input
    this.schema = z.object({
      prompt: z
        .string()
        .min(1)
        .describe('Text prompt for image generation. Required for image generation.'),
      width: z
        .number()
        .optional()
        .default(1024)
        .describe('Width of the generated image in pixels. Must be a multiple of 32. Default is 1024.'),
      height: z
        .number()
        .optional()
        .default(768)
        .describe('Height of the generated image in pixels. Must be a multiple of 32. Default is 768.'),
      seed: z
        .number()
        .optional()
        .describe('Optional seed for reproducibility.'),
      num_steps: z
        .number()
        .optional()
        .default(50)
        .describe('Number of steps to run the model for, a number from 1 to 50. Default is 50.'),
      guidance: z
        .number()
        .optional()
        .default(3.0)
        .describe('Guidance scale for the model. Default is 3.0.'),
      negative_prompt: z
        .string()
        .optional()
        .describe('Negative prompt to exclude certain elements from the image.')
    });
  }

  getAxiosConfig() {
    const config = {};
    if (process.env.PROXY) {
      config.httpsAgent = new HttpsProxyAgent(process.env.PROXY);
    }
    return config;
  }

  /** @param {Object|string} value */
  getDetails(value) {
    if (typeof value === 'string') {
      return value;
    }
    return JSON.stringify(value, null, 2);
  }

  getApiKey() {
    const apiKey = process.env.LITELLM_API_KEY || '';
    if (!apiKey && !this.override) {
      throw new Error('Missing LITELLM_API_KEY environment variable.');
    }
    return apiKey;
  }

  getBaseUrl() {
    const baseUrl = process.env.LITELLM_BASE_URL || '';
    if (!baseUrl && !this.override) {
      throw new Error('Missing LITELLM_BASE_URL environment variable.');
    }
    return baseUrl;
  }

  wrapInMarkdown(imageUrl) {
    const serverDomain = process.env.DOMAIN_SERVER || 'http://localhost:3080';
    return `![generated image](${serverDomain}${imageUrl})`;
  }

  returnValue(value) {
    if (this.isAgent === true && typeof value === 'string') {
      return [value, {}];
    } else if (this.isAgent === true && typeof value === 'object') {
      if (Array.isArray(value)) {
        return value;
      }
      return [displayMessage, value];
    }
    return value;
  }

  async _call(data) {
    const { prompt, width, height, seed, num_steps, guidance, negative_prompt } = data;

    // Validate required prompt
    if (!prompt) {
      throw new Error('Missing required field: prompt');
    }

    // Build the payload for the image generation request
    let payload = {
      model: this.model,
      prompt: prompt,
      n: 1, // Generate one image at a time
      size: `${width}x${height}`
    };

    // Add optional parameters if provided
    if (seed !== undefined) {
      payload.seed = seed;
    }
    
    if (num_steps !== undefined) {
      payload.steps = num_steps;
    }
    
    if (guidance !== undefined) {
      payload.guidance = guidance;
    }
    
    if (negative_prompt) {
      payload.negative_prompt = negative_prompt;
    }

    // Construct the full URL for the image generation endpoint
    const generateUrl = `${this.baseUrl}/v1/images/generations`;

    logger.debug('[LiteLLM] Generating image with payload:', payload);
    logger.debug('[LiteLLM] Using endpoint:', generateUrl);

    let response;
    try {
      logger.debug('[LiteLLM] Sending request to LiteLLM API with payload:', JSON.stringify(payload, null, 2));
      response = await axios.post(generateUrl, payload, {
        headers: {
          'Authorization': `Bearer ${this.apiKey}`,
          'Content-Type': 'application/json',
          'Accept': 'application/json',
        },
        ...this.getAxiosConfig(),
      });
      logger.debug('[LiteLLM] Received response from API. Status:', response.status);
      logger.debug('[LiteLLM] Response data:', JSON.stringify(response.data, null, 2));
    } catch (error) {
      const details = this.getDetails(error?.response?.data || error.message);
      logger.error('[LiteLLM] Error while submitting image generation request:', details);
      logger.error('[LiteLLM] Full error object:', JSON.stringify(error, Object.getOwnPropertyNames(error), 2));
      
      return this.returnValue(
        `Something went wrong when trying to generate the image. The LiteLLM API may be unavailable:
        Error Message: ${details}`,
      );
    }

    // Check if we got a response
    if (!response || !response.data) {
      logger.error('[LiteLLM] No response data received from API.');
      return this.returnValue('No response data received from LiteLLM API.');
    }

    logger.debug('[LiteLLM] Response received', response.data);

    // Extract image data from response
    const imageData = response.data.data[0];
    logger.debug('[LiteLLM] Extracted image data:', JSON.stringify(imageData, null, 2));
    if (!imageData) {
      logger.error('[LiteLLM] No image data received from API. Response:', response.data);
      return this.returnValue('No image data received from LiteLLM API.');
    }

    // Extract only the base64 JSON data from the response
    const imageBase64 = imageData.b64_json;
    if (!imageBase64) {
      logger.error('[LiteLLM] No base64 image data found in response.');
      return this.returnValue('No base64 image data in API response.');
    }
    
    // If we have base64 data, we need to convert it
    if (imageBase64) {
      logger.debug('[LiteLLM] Processing base64 image data');
      // For agents, we can return base64 directly
      if (this.isAgent) {
        try {
          const content = [
            {
              type: ContentTypes.IMAGE_URL,
              image_url: {
                url: `data:image/png;base64,${imageBase64}`,
              },
            },
          ];

          const response = [
            {
              type: ContentTypes.TEXT,
              text: displayMessage,
            },
          ];
          
          logger.debug('[LiteLLM] Returning base64 image content for agent', content);
          return [response, { content }];
        } catch (error) {
          logger.error('Error processing base64 image for agent:', error);
          return this.returnValue(`Failed to process the image. ${error.message}`);
        }
      }
      
      // For non-agents, we need to save the image
      // Convert base64 to buffer for saving
      const imageBuffer = Buffer.from(imageBase64, 'base64');
      imageUrl = `data:image/png;base64,${imageBase64}`;
    } else if (!imageUrl) {
      logger.error('[LiteLLM] No image URL or base64 data in response.');
      return this.returnValue('No image URL or base64 data in API response.');
    }

    // Process and save the image
    const imageName = `img-${uuidv4()}.png`;

    if (this.isAgent && !imageBase64) {
      try {
        logger.debug('[LiteLLM] Fetching image from URL for agent:', imageUrl);
        // Fetch the image and convert to base64 for agent
        const fetchOptions = {};
        if (process.env.PROXY) {
          fetchOptions.agent = new HttpsProxyAgent(process.env.PROXY);
        }
        const imageResponse = await fetch(imageUrl, fetchOptions);
        logger.debug('[LiteLLM] Image fetch response status:', imageResponse.status);
        const arrayBuffer = await imageResponse.arrayBuffer();
        const base64 = Buffer.from(arrayBuffer).toString('base64');
        const content = [
          {
            type: ContentTypes.IMAGE_URL,
            image_url: {
              url: `data:image/png;base64,${base64}`,
            },
          },
        ];

        const response = [
          {
            type: ContentTypes.TEXT,
            text: displayMessage,
          },
        ];
         
        logger.debug('[LiteLLM] Returning fetched image content for agent');
        return [response, { content }];
      } catch (error) {
        logger.error('Error processing image for agent:', error);
        return this.returnValue(`Failed to process the image. ${error.message}`);
      }
    }

    try {
      logger.debug('[LiteLLM] Saving image:', imageUrl);
      
      // If we have base64 data, use it directly
      if (imageBase64) {
        logger.debug('[LiteLLM] Processing base64 image data for saving');
        const imageBuffer = Buffer.from(imageBase64, 'base64');
        // Save the image buffer to file
        const result = await this.processFileURL({
          fileStrategy: this.fileStrategy,
          userId: this.userId,
          buffer: imageBuffer,
          fileName: imageName,
          basePath: 'images',
          context: FileContext.image_generation,
        });
         
        logger.debug('[LiteLLM] Image saved to path:', result.filepath);
        this.result = this.returnMetadata ? result : this.wrapInMarkdown(result.filepath);
        logger.debug('[LiteLLM] Returning result:', JSON.stringify(this.result, null, 2));
        return this.returnValue(this.result);
      } else {
        logger.debug('[LiteLLM] Downloading image from URL for saving');
        // Otherwise, download from URL
        const result = await this.processFileURL({
          fileStrategy: this.fileStrategy,
          userId: this.userId,
          URL: imageUrl,
          fileName: imageName,
          basePath: 'images',
          context: FileContext.image_generation,
        });
         
        logger.debug('[LiteLLM] Image saved to path:', result.filepath);
        this.result = this.returnMetadata ? result : this.wrapInMarkdown(result.filepath);
        logger.debug('[LiteLLM] Returning result:', JSON.stringify(this.result, null, 2));
        return this.returnValue(this.result);
      }
    } catch (error) {
      const details = this.getDetails(error?.message ?? 'No additional error details.');
      logger.error('Error while saving the image:', details);
      logger.error('Full error:', JSON.stringify(error, Object.getOwnPropertyNames(error), 2));
      return this.returnValue(`Failed to save the image locally. ${details}`);
    }
  }
}

module.exports = LiteLLMImage;