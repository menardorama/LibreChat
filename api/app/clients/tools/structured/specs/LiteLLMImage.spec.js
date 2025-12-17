const axios = require('axios');
const { logger } = require('@librechat/data-schemas');
const LiteLLMImage = require('../LiteLLMImage');

jest.mock('axios');
jest.mock('@librechat/data-schemas', () => {
  return {
    logger: {
      info: jest.fn(),
      warn: jest.fn(),
      debug: jest.fn(),
      error: jest.fn(),
    },
  };
});

jest.mock('tiktoken', () => {
  return {
    encoding_for_model: jest.fn().mockReturnValue({
      encode: jest.fn(),
      decode: jest.fn(),
    }),
  };
});

const processFileURL = jest.fn();

jest.mock('fs', () => {
  return {
    existsSync: jest.fn(),
    mkdirSync: jest.fn(),
    promises: {
      writeFile: jest.fn(),
      readFile: jest.fn(),
      unlink: jest.fn(),
    },
  };
});

jest.mock('path', () => {
  return {
    resolve: jest.fn(),
    join: jest.fn(),
    relative: jest.fn(),
    extname: jest.fn().mockImplementation((filename) => {
      return filename.slice(filename.lastIndexOf('.'));
    }),
  };
});

describe('LiteLLMImage', () => {
  let originalEnv;
  let litellmImage;
  const mockApiKey = 'mock_api_key';
  const mockBaseUrl = 'http://localhost:8000';

  beforeAll(() => {
    // Save the original process.env
    originalEnv = { ...process.env };
  });

  beforeEach(() => {
    // Reset the process.env before each test
    jest.resetModules();
    process.env = { 
      ...originalEnv, 
      LITELLM_API_KEY: mockApiKey,
      LITELLM_BASE_URL: mockBaseUrl
    };
    // Instantiate LiteLLMImage for tests
    litellmImage = new LiteLLMImage({ processFileURL });
  });

  afterEach(() => {
    jest.clearAllMocks();
    // Restore the original process.env after each test
    process.env = originalEnv;
  });

  it('should throw an error if all potential API keys are missing', () => {
    delete process.env.LITELLM_API_KEY;
    delete process.env.LITELLM_BASE_URL;
    expect(() => new LiteLLMImage()).toThrow('Missing LITELLM_API_KEY environment variable.');
  });

  it('should throw an error if base URL is missing', () => {
    delete process.env.LITELLM_BASE_URL;
    expect(() => new LiteLLMImage()).toThrow('Missing LITELLM_BASE_URL environment variable.');
  });

  it('should generate markdown image URL correctly', () => {
    const imageName = 'test.png';
    const markdownImage = litellmImage.wrapInMarkdown(imageName);
    expect(markdownImage).toBe('![generated image](http://localhost:3080test.png)');
  });

  it('should call LiteLLM API with correct parameters', async () => {
    const mockData = {
      prompt: 'A test prompt',
      width: 1024,
      height: 768,
      seed: 12345,
      num_steps: 30,
      guidance: 3.5
    };

    const mockResponse = {
      data: {
        data: [
          {
            url: 'http://example.com/img-test.png',
          },
        ],
      },
    };

    axios.post.mockResolvedValue(mockResponse);
    processFileURL.mockResolvedValue({
      filepath: 'http://example.com/img-test.png',
    });

    const result = await litellmImage._call(mockData);

    expect(axios.post).toHaveBeenCalledWith(
      'http://localhost:8000/v1/images/generations',
      {
        model: 'flux-2-dev',
        prompt: 'A test prompt',
        n: 1,
        size: '1024x768',
        seed: 12345,
        steps: 30,
        guidance: 3.5
      },
      {
        headers: {
          'Authorization': 'Bearer mock_api_key',
          'Content-Type': 'application/json',
          'Accept': 'application/json',
        },
        httpsAgent: undefined,
      }
    );

    expect(result).toContain('![generated image]');
  });

  it('should handle base64 encoded image response', async () => {
    const mockData = {
      prompt: 'A test prompt',
    };

    const mockBase64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==';
    const mockResponse = {
      data: {
        data: [
          {
            b64_json: mockBase64,
          },
        ],
      },
    };

    axios.post.mockResolvedValue(mockResponse);
    processFileURL.mockResolvedValue({
      filepath: 'http://example.com/img-test.png',
    });

    const result = await litellmImage._call(mockData);

    expect(axios.post).toHaveBeenCalledWith(
      'http://localhost:8000/v1/images/generations',
      {
        model: 'flux-2-dev',
        prompt: 'A test prompt',
        n: 1,
        size: '1024x768'
      },
      {
        headers: {
          'Authorization': 'Bearer mock_api_key',
          'Content-Type': 'application/json',
          'Accept': 'application/json',
        },
        httpsAgent: undefined,
      }
    );

    expect(result).toContain('![generated image]');
  });

  it('should throw an error if prompt is missing', async () => {
    const mockData = {
      width: 1024,
      height: 768,
    };
    await expect(litellmImage._call(mockData)).rejects.toThrow('Missing required field: prompt');
  });

  it('should log an error and return message if there is an error calling the API', async () => {
    const mockData = {
      prompt: 'A test prompt',
    };
    
    const error = new Error('Network error');
    axios.post.mockRejectedValue(error);
    
    const result = await litellmImage._call(mockData);
    
    expect(logger.error).toHaveBeenCalledWith('[LiteLLM] Error while submitting image generation request:', error.message);
    expect(result).toContain('Something went wrong when trying to generate the image');
  });

  it('should log an error and return the image URL if there is an error saving the image', async () => {
    const mockData = {
      prompt: 'A test prompt',
    };
    
    const mockResponse = {
      data: {
        data: [
          {
            url: 'http://example.com/img-test.png',
          },
        ],
      },
    };
    
    const error = new Error('Error while saving the image');
    axios.post.mockResolvedValue(mockResponse);
    processFileURL.mockRejectedValue(error);
    
    const result = await litellmImage._call(mockData);
    
    expect(logger.error).toHaveBeenCalledWith('Error while saving the image:', error);
    expect(result).toBe('Failed to save the image locally. Error while saving the image');
  });

  it('should handle error when saving image fails', async () => {
    const mockData = {
      prompt: 'A test prompt',
    };
    
    const mockImageUrl = 'http://example.com/img-test.png';
    const mockResponse = { 
      data: { 
        data: [{ url: mockImageUrl }] 
      } 
    };
    
    const error = new Error('Error while saving to storage');
    axios.post.mockResolvedValue(mockResponse);
    processFileURL.mockRejectedValue(error);

    const result = await litellmImage._call(mockData);

    expect(logger.error).toHaveBeenCalledWith('Error while saving the image:', error);
    expect(result).toContain('Failed to save the image');
  });
});