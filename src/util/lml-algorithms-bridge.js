const tf = require('@tensorflow/tfjs');
const client = require('lml-algorithms');

const resolveMode = () => {
  if (typeof globalThis !== 'undefined') {
    const globalMode = globalThis.LML_ALGO_MODE || globalThis.__LML_ALGO_MODE;
    if (globalMode) return globalMode;
  }
  if (typeof window !== 'undefined') {
    const stored = window.localStorage?.getItem('LML_ALGO_MODE');
    if (stored) return stored;
  }
  return process.env.LML_ALGO_MODE || 'client';
};

const resolveApiBase = () => {
  if (typeof globalThis !== 'undefined') {
    const globalBase = globalThis.LML_ALGO_BASE_URL || globalThis.__LML_ALGO_BASE_URL;
    if (globalBase) return globalBase;
  }
  if (typeof window !== 'undefined') {
    const stored = window.localStorage?.getItem('LML_ALGO_BASE_URL');
    if (stored) return stored;
  }
  return process.env.LML_ALGO_BASE_URL || '';
};

const isServerMode = () => resolveMode() === 'server';
let cachedVocabulary = null;

const getToken = () => {
  if (typeof window === 'undefined') return null;
  return window.localStorage?.getItem('qr_token') || null;
};

const getStudentHeaders = () => {
  if (typeof window === 'undefined') return {};
  const studentToken = window.localStorage?.getItem('student_token');
  const sessionId = window.localStorage?.getItem('student_session_id');
  if (!studentToken || !sessionId) return {};
  return {
    'X-Student-Token': studentToken,
    'X-Student-Session': sessionId
  };
};

const notifyApiError = (message) => {
  if (typeof window === 'undefined') return;
  window.dispatchEvent(
    new CustomEvent('lml-api-error', {
      detail: { message }
    })
  );
};

const parseErrorPayload = (text) => {
  if (!text) return { message: '' };
  try {
    const parsed = JSON.parse(text);
    if (parsed && typeof parsed.error === 'string') {
      return { message: parsed.error };
    }
  } catch {}
  return { message: text };
};

const getUserMessageForStatus = (status, rawMessage) => {
  if (status === 429) {
    return 'Ahora mismo todos los accesos de estudiantes estan ocupados. Espera un momento y vuelve a intentarlo.';
  }
  if (status === 503) {
    return 'El servicio de algoritmos no esta disponible en este momento. Intentalo mas tarde.';
  }
  if (status === 401 || status === 403) {
    return 'Tu acceso a los algoritmos no esta activo. Inicia sesion o revisa tu suscripcion.';
  }
  if (status >= 500) {
    return 'Tenemos un problema temporal con los algoritmos. Intentalo de nuevo mas tarde.';
  }
  if (rawMessage) {
    return 'No podemos usar los algoritmos ahora mismo. Intentalo de nuevo mas tarde.';
  }
  return 'No podemos usar los algoritmos porque no hay conexion. Revisa tu red e intentalo de nuevo.';
};

const requestJson = async (path, payload) => {
  const token = getToken();
  const studentHeaders = getStudentHeaders();
  let response;
  try {
    response = await fetch(`${resolveApiBase()}${path}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...(!token ? studentHeaders : {})
      },
      body: JSON.stringify(payload ?? {})
    });
  } catch (error) {
    notifyApiError('No podemos conectar con los algoritmos. Revisa tu conexion e intentalo de nuevo.');
    throw error;
  }

  if (!response.ok) {
    const text = await response.text();
    const { message } = parseErrorPayload(text);
    const userMessage = getUserMessageForStatus(response.status, message);
    notifyApiError(userMessage);
    const error = new Error(message || `Request failed: ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return response.json();
};

const buildVocabulary = async (texts) => {
  if (!isServerMode()) {
    cachedVocabulary = client.buildVocabulary(texts);
    return cachedVocabulary;
  }
  const result = await requestJson('/api/lml/v2/bow/vocabulary', { texts });
  cachedVocabulary = result.vocabulary || [];
  return cachedVocabulary;
};

const setVocabulary = (vocabulary) => {
  cachedVocabulary = vocabulary;
  if (!isServerMode()) {
    client.setVocabulary?.(vocabulary);
  }
};

const bowEncoder = async (texts) => {
  if (!isServerMode()) {
    return client.bowEncoder(texts);
  }
  const result = await requestJson('/api/lml/v2/encode/bow', {
    texts,
    vocabulary: cachedVocabulary || []
  });
  return tf.tensor(result.features);
};

const numericalEncoder = async (items) => {
  if (!isServerMode()) {
    return client.numericalEncoder(items);
  }
  const result = await requestJson('/api/lml/v2/encode/numerical', { items });
  return tf.tensor(result.features);
};

const getMobilenetEncoder = (baseUrl) => {
  if (!isServerMode()) {
    return client.getMobilenetEncoder(baseUrl);
  }
  return async (images) => {
    const result = await requestJson('/api/lml/v2/encode/image', { images });
    return tf.tensor(result.features);
  };
};

const audioEncoder = async (samples) => {
  return client.audioEncoder(samples);
};

class ServerSequential {
  constructor() {
    this.hyperparams = {
      learningRate: 0.001,
      batchSize: 10,
      epochs: 20
    };
    this.labels = [];
    this.serializedModel = null;
    this.info = null;
    this.isTrained = false;
  }

  setHyperParameters(params) {
    this.hyperparams = params;
  }

  async train(features, percentageForValidation = 0, onBatchEnd = null) {
    const featuresByLabel = {};
    for (const [label, tensor] of features.entries()) {
      featuresByLabel[label] = await tensor.array();
    }

    const result = await requestJson('/api/lml/v2/model/train', {
      algorithm: 'sequential',
      featuresByLabel,
      hyperparams: this.hyperparams,
      percentageForValidation
    });

    this.labels = result.labels || [];
    this.serializedModel = result.model || null;
    this.info = result.info || null;
    this.isTrained = true;

    let validationDataset = null;
    if (result.validationDataset) {
      validationDataset = {
        tensor_inputs: tf.tensor(result.validationDataset.tensor_inputs),
        tensor_outputs: tf.tensor(result.validationDataset.tensor_outputs)
      };
    }

    return {
      model: this,
      info: result.info || null,
      validationDataset
    };
  }

  async classify(inputTensor) {
    const input = await inputTensor.array();
    const result = await requestJson('/api/lml/v2/model/classify', {
      algorithm: 'sequential',
      labels: this.labels,
      model: this.serializedModel,
      input
    });
    inputTensor.dispose();
    return result.results || [];
  }

  async serialize() {
    return this.serializedModel;
  }

  async saveToLocalstorage(datatype, encoder) {
    const lmlModel = {
      model: this.serializedModel,
      data: datatype,
      encoder
    };
    localStorage.setItem('lmlModel', JSON.stringify(lmlModel));
    return lmlModel;
  }
}

class ServerKNN {
  constructor() {
    this.labels = [];
    this.hyperparams = { K: 3 };
    this.serializedModel = null;
    this.isTrained = false;
  }

  setHyperParameters(params) {
    this.hyperparams = params;
  }

  async train(features, percentageForValidation = 0) {
    const featuresByLabel = {};
    for (const [label, tensor] of features.entries()) {
      featuresByLabel[label] = await tensor.array();
    }

    const result = await requestJson('/api/lml/v2/model/train', {
      algorithm: 'knn',
      featuresByLabel,
      hyperparams: this.hyperparams,
      percentageForValidation
    });

    this.labels = result.labels || [];
    this.serializedModel = result.model || null;
    this.isTrained = true;

    let validationDataset = null;
    if (result.validationDataset) {
      validationDataset = {
        tensor_inputs: tf.tensor(result.validationDataset.tensor_inputs),
        tensor_outputs: tf.tensor(result.validationDataset.tensor_outputs)
      };
    }

    return {
      model: this,
      info: null,
      validationDataset
    };
  }

  async classify(inputTensor) {
    const input = await inputTensor.array();
    const result = await requestJson('/api/lml/v2/model/classify', {
      algorithm: 'knn',
      labels: this.labels,
      model: this.serializedModel,
      input
    });
    inputTensor.dispose();
    return result.results || [];
  }

  async serialize() {
    return this.serializedModel;
  }

  async saveToLocalstorage(datatype, encoder) {
    const lmlModel = {
      model: this.serializedModel,
      data: datatype,
      encoder
    };
    localStorage.setItem('lmlModel', JSON.stringify(lmlModel));
    return lmlModel;
  }
}

module.exports = {
  isServerMode,
  resolveMode,
  buildVocabulary,
  setVocabulary,
  bowEncoder,
  numericalEncoder,
  getMobilenetEncoder,
  audioEncoder,
  LMLModelFactory: client.LMLModelFactory,
  ClientLMLSequential: client.LMLSequential,
  ClientKNN: client.KNN,
  ServerSequential,
  ServerKNN,
  transformObjectToMapWithTensors: client.transformObjectToMapWithTensors,
  combineMapsOfTensors: client.combineMapsOfTensors,
  extendArraysInObject: client.extendArraysInObject,
  collectExample: client.collectExample,
  LMLSequential: isServerMode() ? ServerSequential : client.LMLSequential,
  KNN: isServerMode() ? ServerKNN : client.KNN
};
