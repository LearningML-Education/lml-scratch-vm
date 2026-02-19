require("@babel/polyfill");
const ArgumentType = require('../../extension-support/argument-type');
const BlockType = require('../../extension-support/block-type');
const Runtime = require('../../engine/runtime');
const Cast = require('../../util/cast');
const base64js = require('base64-js');
const tf = require('@tensorflow/tfjs');
const formatMessage = require('format-message');
const {
    isServerMode,
    numericalEncoder,
    bowEncoder,
    buildVocabulary,
    setVocabulary,
    getMobilenetEncoder,
    LMLModelFactory,
    ClientLMLSequential,
    ClientKNN,
    ServerSequential,
    ServerKNN,
    transformObjectToMapWithTensors,
    combineMapsOfTensors,
    extendArraysInObject,
    collectExample,
    audioEncoder
} = require('../../util/lml-algorithms-bridge');
const getBlockIconURI = require("./blockIcon");
const Swal = require("sweetalert2");
const { serialize } = require("../../serialization/sb3");
const { serializeSound, deserializeSound } = require('./utils/audio');
const { parseNumericalEntry } = require('./utils/validation');
const { flattenTextDataset, mergeVocabulary } = require('./utils/vocabulary');
const DatasetState = require('./utils/dataset-state');
const Errors = {
    NO_ENCODER: 'NO ENCODER YET',
    NO_MODEL: 'NO MODEL YET',
    NO_VOCABULARY: 'NO VOCABULARY',
    NO_IMAGE: 'NO_IMAGE',
    NO_VIDEO: 'NO VIDEO',
    BAD_STRING: 'BAD STRING',
    VIDEO_OFF: 'video is off',
    BAD_IMAGE: 'BAD IMAGE',
    BAD_NUMBER: 'BAD NUMBER OR BAD DIMENSION'
};

/**
 * Icon png to be displayed at the left edge of each extension block, encoded as a data URI.
 * @type {string}
 */

const blockIconURI = getBlockIconURI();

const IMAGE_SIZE = 227;

const VideoState = {
    /** Video turned off. */
    OFF: 'off',

    /** Video turned on with default y axis mirroring. */
    ON: 'on',

    /** Video turned on without default y axis mirroring. */
    ON_FLIPPED: 'on-flipped'
};

const ModelName = {
    SEQUENTIAL: 'sequential',
    KNN: 'knn'
}

const SequentialHyperparam = {
    EPOCHS: 'epochs',
    BATCH_SIZE: 'batchSize',
    LEARNING_RATE: 'learningRate'
}

const KNNHyperparam = {
    K: 'number of neighbors'
}

const InputType = {
    VIDEO: 'video',
    COSTUME: 'costume',
    TEXT: 'text',
    NUMBERS: 'numbers'
}

const ModelType = {
    TEXT: 'text',
    IMAGE: 'image',
    NUMBER: 'numerical'
}

const normalizeVocabulary = (candidate) => {
    if (Array.isArray(candidate)) {
        return candidate.length ? candidate : null;
    }
    if (candidate && Array.isArray(candidate.vocabulary)) {
        return candidate.vocabulary.length ? candidate.vocabulary : null;
    }
    if (candidate && typeof candidate === 'object') {
        const values = Object.values(candidate);
        if (values.length && values.every(item => typeof item === 'string' || typeof item === 'number')) {
            return values;
        }
    }
    return null;
};

const resolveMobilenetBaseUrl = () => {
    if (typeof globalThis !== 'undefined') {
        const globalBase =
            globalThis.MOBILENET_BASE_URL ||
            globalThis.__MOBILENET_BASE_URL;
        if (globalBase) return globalBase;
    }
    if (typeof window !== 'undefined') {
        const stored = window.localStorage?.getItem('MOBILENET_BASE_URL');
        if (stored) return stored;
    }
    return process.env.MOBILENET_BASE_URL || '';
};

class Scratch3LearningMLBlocks {
    /**
     * @return {string} - the name of this extension.
     */
    static get EXTENSION_NAME() {
        return 'learningml';
    }

    /**
     * @return {string} - the ID of this extension.
     */
    static get EXTENSION_ID() {
        return 'learningml';
    }

    /**
     * Construct a set of Echidna blocks.
     * @param {Runtime} runtime - the Scratch 3.0 runtime.
     */
    constructor(runtime) {

        this.runtime = runtime;
        this.state = new DatasetState();
        // Toggle to enable verbose logs during local debugging.
        this.debugEnabled = true;
        this.webglFallbackAttempted = false;
        this.useServerAlgorithms = isServerMode();
        if (this.debugEnabled) {
            console.log(`LML_ALGO_MODE=${this.useServerAlgorithms ? 'server' : 'client'}`);
        }
        this.forceCpuBackendForChrome();
        this.apiErrorListener = null;
        if (this.useServerAlgorithms) {
            this.apiErrorListener = (event) => {
                const message = event?.detail?.message;
                if (typeof message === 'string' && message.trim()) {
                    Swal.fire({
                        title: 'Algoritmos no disponibles',
                        text: message.trim()
                    });
                }
            };
            window.addEventListener('lml-api-error', this.apiErrorListener);
        }

        this.runtime.on(Runtime.PROJECT_LOADED, () => {
            if (this.debugEnabled) {
                console.log("PROJECT_LOADED event fired");
            }
            // this.runtime.modelZipContent es definido solo cuando se ha realizado
            // la carga de un modelo desde el menú `Archivo -> Load ML Model from your computer`
            this.runtime.modelZipContent = null;
            this.loadModel();
            if (this.debugEnabled) {
                console.log("PROJECT LOADED");
            }
        });

        this.bcEditor = new BroadcastChannel('lml-editor');
        this.bcEditor.addEventListener('message', message => {
            if (message.data == 'updateModel') {
                this.resetDataset();
                this.resetFeatures();
                this.loadModel();
            }

            if (message.data == 'showModelInfo') {
                this.showModelInfo();
            }
        })

    }

    showModelInfo() {
        Swal.fire({
            title: "Información sobre el Modelo",
            html: `                    
                <p>
                    <b>Nombre</b>: ${this.runtime.lmlModelMetadata.data.name}
                </p>
                ${('dimension' in this.runtime.lmlModelMetadata.data && this.runtime.lmlModelMetadata.data.type == 'numerical') ?
                    '<p><b>Dimensión:</b> ' + this.runtime.lmlModelMetadata.data.dimension + '</p>' :
                    ''
                }
                <p>
                    <b>Tipo de dato:</b> ${this.runtime.lmlModelMetadata.data.type}
                </p> 
                <p>
                    <b>Algoritmo:</b> ${this.runtime.lmlModelMetadata.model.metadata.modelAlgorithm}
                </p>
                <p>
                    <b>Etiquetas:</b> ${this.runtime.lmlModelMetadata.model.metadata.labels.join(",")}
                </p> 
                <p>
                    <b>Hiperparámetros:</b> ${JSON.stringify(this.runtime.lmlModelMetadata.model.metadata.hyperparameters)}
                </p>                 
          `,
        });
    }

    loadModel() {
        if (this.debugEnabled) {
            console.log("LOAD MODEL");
        }
        let that = this;
        return LMLModelFactory.load(this.runtime.modelZipContent).then(async result => {
            that.runtime.lmlModelMetadata = result.lmlModelMetadata;
            if (this.useServerAlgorithms && !that.runtime.lmlModelMetadata?.model?.metadata) {
                that.runtime.lmlModelMetadata = {
                    model: {
                        jsonFile: null,
                        weights: null,
                        metadata: {
                            modelAlgorithm: 'sequential',
                            hyperparameters: {
                                learningRate: 0.001,
                                batchSize: 10,
                                epochs: 20
                            },
                            labels: []
                        }
                    },
                    data: {
                        type: 'text',
                        name: 'undefined'
                    }
                };
            }
            if (this.useServerAlgorithms) {
                const algorithm = that.runtime.lmlModelMetadata?.model?.metadata?.modelAlgorithm || 'sequential';
                that.runtime.lmlModel = algorithm === 'knn' ? new ServerKNN() : new ServerSequential();
                let storedModel = that.runtime.lmlModelMetadata?.model;
                if (result.loadedFrom === 'localstorage') {
                    try {
                        const parsed = JSON.parse(localStorage.getItem('lmlModel') || '{}');
                        if (parsed?.model) {
                            storedModel = parsed.model;
                        }
                    } catch {}
                }
                if (result.loadedFrom === 'disk' && storedModel?.weights && storedModel?.jsonFile) {
                    const toBase64 = (arrayBuffer) => {
                        let binary = '';
                        const bytes = new Uint8Array(arrayBuffer);
                        for (let i = 0; i < bytes.byteLength; i++) {
                            binary += String.fromCharCode(bytes[i]);
                        }
                        return btoa(binary);
                    };
                    const readAsText = (file) =>
                        new Promise((resolve, reject) => {
                            const reader = new FileReader();
                            reader.onload = () => resolve(reader.result);
                            reader.onerror = () => reject(reader.error);
                            reader.readAsText(file);
                        });
                    const readAsArrayBuffer = (file) =>
                        new Promise((resolve, reject) => {
                            const reader = new FileReader();
                            reader.onload = () => resolve(reader.result);
                            reader.onerror = () => reject(reader.error);
                            reader.readAsArrayBuffer(file);
                        });
                    try {
                        const jsonText = await readAsText(storedModel.jsonFile);
                        const jsonFile = JSON.parse(jsonText);
                        const weightsBuffer = await readAsArrayBuffer(storedModel.weights);
                        storedModel = {
                            metadata: storedModel.metadata,
                            jsonFile,
                            weights: toBase64(weightsBuffer),
                            features: storedModel.features || null
                        };
                    } catch {}
                }
                if (storedModel && storedModel.metadata) {
                    that.runtime.lmlModel.serializedModel = storedModel;
                    that.runtime.lmlModel.labels = storedModel.metadata.labels || [];
                    that.runtime.lmlModel.isTrained = true;
                }
            } else {
                that.runtime.lmlModel = result.lmlModel;
            }
            if (
                result.loadedFrom === 'disk' &&
                that.runtime.lmlModelMetadata?.data?.type === 'text' &&
                !that.runtime.lmlModelMetadata.encoder
            ) {
                const vocabulary =
                    that.runtime.lmlModelMetadata.data?.vocabulary ||
                    that.runtime.lmlModelMetadata.data?.encoder?.vocabulary;
                if (Array.isArray(vocabulary)) {
                    that.runtime.lmlModelMetadata.encoder = { vocabulary };
                }
            }
            this.setEncoder(that.runtime.lmlModelMetadata.data.type);
            if (result.loadedFrom == 'disk') {
                this.showModelInfo();
            }
            return result;
        });
    }

    resetDataset() {
        try {
            this.runtime.lmlModelMetadata.model.metadata.labels = [];
        } catch {
            if (this.debugEnabled) {
                console.log("this.runtime.lmlModelMetadata.model.metadata.label aún no definido");
            }
        }
        this.state.resetDataset(this.runtime.lmlModelMetadata?.model?.metadata?.labels);
    }

    resetFeatures() {
        this.state.resetFeatures();
    }

    setModelDataType(modelDataType) {
        this.resetDataset();
        this.resetFeatures();
        if (this.runtime.lmlModelMetadata?.model) {
            delete this.runtime.lmlModelMetadata.model.features;
        }
        if (this.runtime.lmlModelMetadata) {
            delete this.runtime.lmlModelMetadata.encoder;
        }
        this.setEncoder(modelDataType);
    }

    setModelAlgorithm(modelAlgorithm) {
        this.runtime.lmlModelMetadata.model.metadata.modelAlgorithm = modelAlgorithm;
        if (modelAlgorithm === 'knn') {
            this.runtime.lmlModel = this.useServerAlgorithms ? new ServerKNN() : new ClientKNN();
            return;
        }
        this.runtime.lmlModel = this.useServerAlgorithms ? new ServerSequential() : new ClientLMLSequential();
    }

    isModelReady() {
        const model = this.runtime.lmlModel;
        if (!model) {
            return false;
        }
        if (model.model) {
            return true;
        }
        return Boolean(model.isTrained || model.serializedModel);
    }

    forceCpuBackendForChrome() {
        if (typeof navigator === 'undefined') {
            return;
        }
        const ua = navigator.userAgent || '';
        const isChrome = /Chrome\//.test(ua) && !/Edg\//.test(ua) && !/OPR\//.test(ua);
        if (!isChrome) {
            return;
        }
        tf.setBackend('cpu').then(() => tf.ready());
    }

    isWebglError(error) {
        const message = (error?.message || '').toLowerCase();
        return (
            message.includes('webgl') ||
            message.includes('context_lost_webgl') ||
            message.includes('failed to link vertex and fragment shaders') ||
            message.includes('no valid shader program') ||
            message.includes('object does not belong to this context')
        );
    }

    async withWebglFallback(operation) {
        try {
            return await operation();
        } catch (error) {
            if (this.webglFallbackAttempted || !this.isWebglError(error) || tf.getBackend?.() !== 'webgl') {
                throw error;
            }
            this.webglFallbackAttempted = true;
            await tf.setBackend('cpu');
            await tf.ready();
            return operation();
        }
    }

    setEncoder(modelDataType) {
        this.runtime.lmlModelMetadata.data.type = modelDataType;
        switch (modelDataType) {
            case 'text':
                this.encoder = bowEncoder;
                if (this.runtime.lmlModelMetadata.encoder) {
                    const vocabulary = normalizeVocabulary(this.runtime.lmlModelMetadata.encoder.vocabulary || this.runtime.lmlModelMetadata.encoder);
                    if (vocabulary) {
                        setVocabulary(vocabulary);
                    }
                }
                break;
            case 'image':
                this.encoder = getMobilenetEncoder(resolveMobilenetBaseUrl());
                break;
            case 'numerical':
                this.encoder = numericalEncoder;
                break;
            case 'audio':
                this.encoder = audioEncoder;
        }
    }

    setModelHyperParameters() {
        this.runtime.lmlModel.setHyperParameters(this.runtime.lmlModelMetadata.model.metadata.hyperparameters);
    }

    saveModelToLocalstorage() {
        let datatype = this.runtime.lmlModelMetadata.data;
        let encoder = this.runtime.lmlModelMetadata.encoder;
        return this.runtime.lmlModel.saveToLocalstorage(datatype, encoder).then(r => {
            return r;
        });
    }

    encodeDataURI(asset) {
        let data = base64js.fromByteArray(asset.data)
        return `data:${asset.assetType.contentType};base64,${data}`;
    }

    getBlocks() {
        let blocks = [
            /* {
                opcode: 'debug',
                blockType: BlockType.REPORTER,
                text: formatMessage({
                    id: 'learningml.debug',
                    default: 'DEBUG',
                    description: 'DEBUG'
                }),
                arguments: {
                    ITEM: {
                        type: ArgumentType.STRING,
                        defaultValue: 'item'
                    }
                }
            }, */
            {
                opcode: 'classifyItem',
                blockType: BlockType.REPORTER,
                text: formatMessage({
                    id: 'learningml.classifyItem',
                    default: 'Classify item [ITEM]',
                    description: 'classify an item'
                }),
                arguments: {
                    ITEM: {
                        type: ArgumentType.STRING,
                        defaultValue: 'item'
                    }
                }
            },

            {
                opcode: 'confidenceItem',
                blockType: BlockType.REPORTER,
                text: formatMessage({
                    id: 'learningml.confidenceItem',
                    default: 'Confidence for item [ITEM]',
                    description: 'Confidence of a classificationm'
                }),
                arguments: {
                    ITEM: {
                        type: ArgumentType.STRING,
                        defaultValue: 'item'
                    }
                }
            },
            {
                opcode: 'currentCostume',
                blockType: BlockType.REPORTER,
                text: formatMessage({
                    id: 'learningml.currentcostume',
                    default: 'Current costume',
                    description: 'Current costume'
                }),
            },
            {
                opcode: 'videoImage',
                blockType: BlockType.REPORTER,
                text: formatMessage({
                    id: 'learningml.videoimage',
                    default: 'Video image',
                    description: 'Video image'
                }),
            },
            {
                opcode: 'videoToggle',
                text: formatMessage({
                    id: 'learningml.turnvideoonoff',
                    default: 'Turn video [VIDEO_STATE]',
                    description: 'Turn video On/Off'
                }),
                arguments: {
                    VIDEO_STATE: {
                        type: ArgumentType.NUMBER,
                        menu: 'VIDEO_STATE',
                        defaultValue: VideoState.ON
                    }
                }
            },
            {
                opcode: 'recordAudio',
                blockType: BlockType.REPORTER,
                text: formatMessage({
                    id: 'learningml.recordaudio',
                    default: 'Record audio',
                    description: 'Record audio'
                }),
            },
        ];

        blocks = blocks.concat(
            [
                {
                    opcode: 'opsetModelDataType',
                    text: formatMessage({
                        id: 'learningml.opsetModelDataType',
                        default: 'Set model type to [MODEL_TYPE]',
                        description: 'Set model type'
                    }),
                    arguments: {
                        MODEL_TYPE: {
                            type: ArgumentType.STRING,
                            menu: 'MODEL_TYPE',
                            defaultValue: ModelType.TEXT
                        },
                        VALUE: {
                            type: ArgumentType.STRING
                        }
                    }
                },
                {
                    opcode: 'addItemToLabel',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'learningml.addItemToLabel',
                        default: 'Add item [ITEM] to label [LABEL]',
                        description: 'Add an item to a label or class'
                    }),
                    arguments: {
                        ITEM: {
                            type: ArgumentType.STRING,
                            defaultValue: 'item'
                        },
                        LABEL: {
                            type: ArgumentType.STRING,
                            defaultValue: 'label'
                        }
                    }
                },
                {
                    opcode: 'removeLabel',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'learningml.removeLabel',
                        default: 'Remove label [LABEL]',
                        description: 'Remove a label or class'
                    }),
                    arguments: {
                        ITEM: {
                            type: ArgumentType.STRING,
                            defaultValue: 'item'
                        },
                        LABEL: {
                            type: ArgumentType.STRING,
                            defaultValue: 'label'
                        }
                    }
                },
                {
                    opcode: 'setDimension',
                    text: formatMessage({
                        id: 'learningml.setDimension',
                        default: 'Set dimension to [DIMENSION]',
                        description: 'Set dimension to set of numbers recognition'
                    }),
                    arguments: {
                        DIMENSION: {
                            type: ArgumentType.NUMBER,
                            defaultValue: 4
                        }
                    }
                },
                {
                    opcode: 'opsetModelAlgorithm',
                    text: formatMessage({
                        id: 'learningml.opsetModelAlgorithm',
                        default: 'Use [MODEL_ALGORITHM] for learning',
                        description: 'Choose Machine Learning ModelType to build a model'
                    }),
                    arguments: {
                        MODEL_ALGORITHM: {
                            type: ArgumentType.STRING,
                            menu: 'MODEL_ALGORITHM_INFO',
                            defaultValue: ModelName.SEQUENTIAL
                        }
                    }
                },
                {
                    opcode: 'setSequentialHyperParam',
                    text: formatMessage({
                        id: 'learningml.setSequentialHyperParam',
                        default: 'Set [SEQUENTIAL_HYPERPARAM] to [VALUE]',
                        description: 'Set epochs hyperparam'
                    }),
                    arguments: {
                        SEQUENTIAL_HYPERPARAM: {
                            type: ArgumentType.STRING,
                            menu: 'SEQUENTIAL_HYPERPARAM',
                            defaultValue: SequentialHyperparam.EPOCHS
                        },
                        VALUE: {
                            type: ArgumentType.NUMBER
                        }
                    }
                },
                {
                    opcode: 'setKNNHyperParam',
                    text: formatMessage({
                        id: 'learningml.setKNNHyperParam',
                        default: 'Set [KNN_HYPERPARAM] to [VALUE]',
                        description: 'Set epochs hyperparam'
                    }),
                    arguments: {
                        KNN_HYPERPARAM: {
                            type: ArgumentType.STRING,
                            menu: 'KNN_HYPERPARAM',
                            defaultValue: KNNHyperparam.SEQUENTIAL
                        },
                        VALUE: {
                            type: ArgumentType.NUMBER
                        }
                    }
                },
                {
                    opcode: 'learnAndWait',
                    text: formatMessage({
                        id: 'learningml.learnAndWait',
                        default: 'Learn and wait',
                        description: 'Build a new model'
                    }),
                },
            ]
        )


        if (this.debugEnabled) {
            console.log(blocks);
        }
        return blocks;
    }

    getInfo() {

        return {
            id: Scratch3LearningMLBlocks.EXTENSION_ID,
            name: Scratch3LearningMLBlocks.EXTENSION_NAME,
            blockIconURI: blockIconURI,
            showStatusButton: false,
            color1: "#61CE70",
            color2: "#619E70",
            color3: "#3d3a37",
            blocks: this.getBlocks(),
            menus: {

                VIDEO_STATE: {
                    acceptReporters: true,
                    items: this.VIDEO_STATE_INFO
                },
                MODEL_ALGORITHM_INFO: {
                    acceptReporters: true,
                    items: this.MODEL_ALGORITHM_INFO
                },
                SEQUENTIAL_HYPERPARAM: {
                    acceptReporters: true,
                    items: this.SEQUENTIAL_HYPERPARAM_INFO
                },
                KNN_HYPERPARAM: {
                    acceptReporters: true,
                    items: this.KNN_HYPERPARAM_INFO
                },
                MODEL_TYPE: {
                    acceptReporters: true,
                    items: this.MODEL_TYPE_INFO
                }

            }
        };
    }
    async classify(item) {
        if (this.debugEnabled) {
            console.log(item);
            console.log("CLASSIFY");
        }
        if (!this.encoder) {
            return Errors.NO_ENCODER;
        }

        if (!this.isModelReady()) {
            return Errors.NO_MODEL;
        }

        return this.withWebglFallback(async () => {
            if (this.runtime.lmlModelMetadata.data.type == 'text') {
                let vocabulary = normalizeVocabulary(this.runtime.lmlModelMetadata.encoder?.vocabulary || this.runtime.lmlModelMetadata.encoder);
                if (!vocabulary) {
                    const texts = flattenTextDataset(this.state.dataset);
                    if (texts.length === 0) {
                        return Errors.NO_VOCABULARY;
                    }
                    vocabulary = await buildVocabulary(texts);
                    this.runtime.lmlModelMetadata.encoder = { vocabulary };
                }
                setVocabulary(vocabulary);
            }

            let encodedItem = item;
            if (this.runtime.lmlModelMetadata.data.type == 'audio') {
                encodedItem = this.deserializeSound(item);
            }

            const features = await this.encoder([encodedItem]);
            const results = await this.runtime.lmlModel.classify(features);
            if (this.debugEnabled) {
                console.log(results);
            }
            return results[0][0];
        });
    }

    async confidence(item) {
        if (!this.encoder) {
            return Errors.NO_ENCODER;
        }

        if (!this.isModelReady()) {
            return Errors.NO_MODEL;
        }

        return this.withWebglFallback(async () => {
            if (this.runtime.lmlModelMetadata.data.type == 'text') {
                let vocabulary = normalizeVocabulary(this.runtime.lmlModelMetadata.encoder?.vocabulary || this.runtime.lmlModelMetadata.encoder);
                if (!vocabulary) {
                    const texts = flattenTextDataset(this.state.dataset);
                    if (texts.length === 0) {
                        return Errors.NO_VOCABULARY;
                    }
                    vocabulary = await buildVocabulary(texts);
                    this.runtime.lmlModelMetadata.encoder = { vocabulary };
                }
                setVocabulary(vocabulary);
            }

            let encodedItem = item;
            if (this.runtime.lmlModelMetadata.data.type == 'audio') {
                encodedItem = this.deserializeSound(item);
            }

            const features = await this.encoder([encodedItem]);
            const results = await this.runtime.lmlModel.classify(features, this.runtime.lmlModelMetadata.model.metadata.labels);
            if (this.debugEnabled) {
                console.log(results);
            }
            let r = parseFloat(100 * results[0][1]).toFixed(3).toString();
            if (r.includes('.')) {
                r = r.replace(/\.?0+$/, '');
            }
            return r;
        });
    }

    classifyItem(args, utils) {
        if (this.runtime.lmlModelMetadata.data.type == 'image') {
            if (args.ITEM == '%__video__%') {
                return this._classifyVideoImage();
            } else {
                return this._classifyCostumeImage(args, utils);
            }
        } else {
            return this.classify(args.ITEM);
        }

    }

    serializeSound(obj) {
        return serializeSound(obj);
    }

    deserializeSound(serializedObj) {
        return deserializeSound(serializedObj);
    }

    confidenceItem(args, utils) {
        if (this.runtime.lmlModelMetadata.data.type == 'image') {
            if (args.ITEM == '%__video__%') {
                return this._classifyVideoImage(false);
            } else {
                return this._classifyCostumeImage(args, utils, false);
            }
        } else {
            return this.confidence(args.ITEM);
        }
    }

    get VIDEO_STATE_INFO() {
        return [{
            text: 'OFF',
            value: VideoState.OFF
        },
        {
            text: 'ON',
            value: VideoState.ON
        },
        {
            text: 'ON FLIPPED',
            value: VideoState.ON_FLIPPED
        }
        ];
    }

    _classifyCostumeImage(args, utils, classify = true) {
        let sprite = utils.target.sprite.costumes[args.ITEM - 1];

        if (sprite == undefined)
            return Promise.resolve(Errors.NO_IMAGE);

        let src = this.encodeDataURI(sprite.asset);

        if (classify) {
            return this.classify(src);
        } else {
            return this.confidence(src);
        }


    }

    _classifyVideoImage(classify = true) {

        if (this.runtime.ioDevices.video.provider._video != null) {

            // Get image data from video element
            let video = this.runtime.ioDevices.video.provider._video;
            video.height = IMAGE_SIZE;
            video.width = IMAGE_SIZE;

            let src = this.takeSnapshot(video);

            if (classify) {
                return this.classify(src);
            } else {
                return this.confidence(src);
            }

        }

        return Promise.resolve(Errors.NO_VIDEO);
    }


    currentCostume(args, utils) {
        return utils.target.currentCostume + 1;
    }

    videoImage(args, utils) {
        return '%__video__%';
    }

    videoToggle(args) {
        const state = args.VIDEO_STATE;
        this.globalVideoState = state;
        if (state === VideoState.OFF) {
            this.runtime.ioDevices.video.disableVideo();
        } else {
            this.runtime.ioDevices.video.enableVideo();
            // Mirror if state is ON. Do not mirror if state is ON_FLIPPED.
            this.runtime.ioDevices.video.mirror = state === VideoState.ON;
        }
    }

    takeSnapshot(video) {
        let draw = document.createElement("canvas");
        draw.width = video.videoWidth;
        draw.height = video.videoHeight;
        let context2D = draw.getContext("2d");
        context2D.drawImage(video, 0, 0, video.videoWidth, video.videoHeight);

        let b64Img = draw.toDataURL('image/jpeg', 0.5);

        return b64Img;
    }

    recordAudio(args) {
        if (this.debugEnabled) {
            console.log(args);
        }
        return collectExample("__").then(result => {
            return this.serializeSound({
                'rawAudio': result.rawAudio,
                'spectrogram': result.spectrogram
            })
        })
    }

    addItemToLabel(args, utils) {
        let item;
        let label = args.LABEL;

        switch (this.runtime.lmlModelMetadata.data.type) {
            case 'text':
                if (typeof args.ITEM != 'string' || args.ITEM == '%__video__%') {
                    return Promise.resolve(Errors.BAD_STRING);
                }
                item = args.ITEM;
                break;
            case 'image':
                if (args.ITEM == '%__video__%') {
                    let video = this.runtime.ioDevices.video.provider._video;
                    if (!video) return Promise.resolve(Errors.VIDEO_OFF);

                    video.height = IMAGE_SIZE;
                    video.width = IMAGE_SIZE;

                    item = this.takeSnapshot(video);

                } else if (Number.isInteger(args.ITEM)) {
                    let sprite = utils.target.sprite.costumes[args.ITEM - 1];
                    item = this.encodeDataURI(sprite.asset);
                } else {
                    return Promise.resolve(Errors.BAD_IMAGE);
                }
                break;
            case 'numerical':
                if (!this.isValidNumberEntry(args.ITEM)) {
                    return Promise.resolve(Errors.BAD_NUMBER);
                }
                item = args.ITEM;
                break;
            case 'audio':
                item = this.deserializeSound(args.ITEM);

        }

        if (!('labels' in this.runtime.lmlModelMetadata.model.metadata)) {
            this.runtime.lmlModelMetadata.model.metadata.labels = [];
        }

        /**
         * Podría ocurrir que se esté construyendo un nuevo dataset existiendo ya
         * un modelo en el localStorage y, por tanto, existiendo la etiqueta en
         * this.runtime.lmlModelMetadata.model.metadata.labels. En ese caso no hay 
         * que añadir la etiqueta a this.runtime.lmlModelMetadata.model.metadata.labels
         */
        this.state.addItem(label, item, this.runtime.lmlModelMetadata.model.metadata.labels);

        if (this.debugEnabled) {
            console.log(this.state.dataset);
        }

        return Promise.resolve("OK");

    }

    removeLabel(args) {
        this.state.removeLabel(args.LABEL, this.runtime.lmlModelMetadata.model.metadata.labels);

        if (this.debugEnabled) {
            console.log(this.state.dataset);
            console.log(this.state.features);
        }
    }


    isValidNumberEntry(entry) {
        const { valid, dimension } = parseNumericalEntry(
            entry,
            this.runtime.lmlModelMetadata.data.dimension
        );
        if (dimension != null) {
            this.runtime.lmlModelMetadata.data.dimension = dimension;
        }
        return valid;

    }

    opsetModelDataType(args) {
        this.setModelDataType(args.MODEL_TYPE);
    }

    opsetModelAlgorithm(args) {
        this.setModelAlgorithm(args.MODEL_ALGORITHM);
    }

    setSequentialHyperParam(args) {
        if (this.debugEnabled) {
            console.log(args);
        }
        switch (args.SEQUENTIAL_HYPERPARAM) {
            case 'epochs':
                this.runtime.lmlModelMetadata.model.metadata.hyperparameters.epochs = parseInt(args.VALUE);
                break;
            case 'batchSize':
                this.runtime.lmlModelMetadata.model.metadata.hyperparameters.batchSize = parseInt(args.VALUE);
                break;
            case 'learningRate':
                this.runtime.lmlModelMetadata.model.metadata.hyperparameters.learningRate = parseFloat(args.VALUE);
                break;

        }

    }

    setKNNHyperParam(args) {
        if (this.debugEnabled) {
            console.log(args);
        }
        this.runtime.lmlModelMetadata.model.metadata.hyperparameters.K = parseInt(args.VALUE);
    }

    setDimension(args) {
        this.runtime.lmlModelMetadata.data.dimension = args.DIMENSION;
    }


    async learnAndWait(args) {

        console.log('useServerAlgorithms', this.useServerAlgorithms);
        console.log('model', this.runtime.lmlModel?.constructor?.name);

        return this.withWebglFallback(async () => {
            /**
             * En el mismo momento en que se genera un nuevo modelo, este ya no coincide con
             * el modelo que se generó en LML-Editor quedando, por tanto, desincronizado.
             * Así que el objeto `lmlModel` del localStorage ya no es necesario, pues solo se usó
             * para generar el modelo cuando se venía de LML-Editor o se cargó el modelo desde disco.
             * Para evitar confusiones, en este momento se borra el `lmlModel` del localStorage.
             * 
             * Si se vuelve a generar un modelo con LML-Editor o cargando desde disco, `lmlModel`
             * volverá a crearse en el localStorage y un nuevo modelo se cargará.
             */
            localStorage.removeItem('lmlModel');
            this.setModelHyperParameters();
            this.resetFeatures();

            /**
             * Si el modelo es de tipo texto, al ser el encoder dependiente
             * del vocabulario y este, a su vez, dependiente de los textos de
             * ejemplo, hay que construir o reconstruir el vocabulario
             */
        if (this.runtime.lmlModelMetadata.data.type == 'text') {
            let texts = flattenTextDataset(this.state.dataset);
            let vocabulary = await buildVocabulary(texts);

            /**
             * si ya se ha cargado un modelo desde el localstorage o desde disco
             * hay que ampliar el vocabulario y extender la dimensión de las features
                 * a la longitud del nuevo vocabulario
                 */
                if ('encoder' in this.runtime.lmlModelMetadata) {
                    let voc0 = this.runtime.lmlModelMetadata.encoder.vocabulary;
                    const merged = mergeVocabulary(voc0, vocabulary);
                    this.runtime.lmlModelMetadata.encoder.vocabulary = merged.vocabulary;
                    setVocabulary(merged.vocabulary);

                    if (merged.delta > 0) {
                        this.runtime.lmlModelMetadata.model.features =
                            extendArraysInObject(this.runtime.lmlModelMetadata.model.features, merged.delta);
                    }
                }
                /**
                 * si el modelo se está creando desde cero (no viene del localstorage
                 * o del disco), hay que definir this.runtime.lmlModelMetadata.encoder.vocabulary
                 */
                else {
                    this.runtime.lmlModelMetadata.encoder = { vocabulary };
                }

            }

            /**
             * Aquí se crea el featureset a partir de los datos que se hayan añadido a 
             * través del bloque add item to label
             */
            const promises = [];
            this.state.dataset.forEach((element, key) => {
                promises.push(this.encoder(Array.from(element)).then(features => {
                    this.state.setFeature(key, features);
                }));
            });

            await Promise.all(promises);
            /**
             * si ya se ha cargado un modelo desde el localstorage o desde disco, hay que 
             * ampliar las features originales con las que se hayan añadido con el bloque
             * add item to label
             */
            if ('features' in this.runtime.lmlModelMetadata.model) {
                let originalFeatures = transformObjectToMapWithTensors(this.runtime.lmlModelMetadata.model.features);
                let expectedDim = null;
                for (const tensor of this.state.features.values()) {
                    if (tensor?.shape?.length) {
                        expectedDim = tensor.shape[1];
                        break;
                    }
                }
                let isCompatible = true;
                if (expectedDim != null) {
                    for (const tensor of originalFeatures.values()) {
                        if (tensor?.shape?.[1] !== expectedDim) {
                            isCompatible = false;
                            break;
                        }
                    }
                }
                if (isCompatible) {
                    this.state.features = combineMapsOfTensors(this.state.features, originalFeatures);
                }
            }
            if (this.debugEnabled) {
                console.log(this.state.features);
            }
            const result = await this.runtime.lmlModel.train(this.state.features);
            if (this.debugEnabled) {
                console.log(result);
            }
            /**
             * Como consecuencia de haber fusionado los datos que ya estaban en el localStorage
             * con los que se han añadido a través de addItemToLabel, el número de etiquetas y/o
             * el orden de estas ha podido variar, por esto hay que actualizar las que estan en el 
             * runtime con las que el proceso de entrenamiento ha definido.
             */
            this.runtime.lmlModelMetadata.model.metadata.labels = this.runtime.lmlModel.labels;

            return result;
        });
    }

    debug() {
        if (!this.debugEnabled) {
            return;
        }
        console.log(this.state.dataset);
        console.log(this.state.features);
        console.log(this.runtime.lmlModel);
        console.log("this.runtime.lmlModelMetadata");
        console.log(this.runtime.lmlModelMetadata);
        console.log("END DEBUG");
    }

    get MODEL_ALGORITHM_INFO() {
        return [{
            text: 'sequential',
            value: ModelName.SEQUENTIAL
        },
        {
            text: 'knn',
            value: ModelName.KNN
        }
        ];
    }

    get SEQUENTIAL_HYPERPARAM_INFO() {
        return [
            {
                text: 'Epochs',
                value: SequentialHyperparam.EPOCHS
            },
            {
                text: 'Batch size',
                value: SequentialHyperparam.BATCH_SIZE
            },
            {
                text: 'Learning rate',
                value: SequentialHyperparam.LEARNING_RATE
            }
        ]
    }

    get KNN_HYPERPARAM_INFO() {
        return [
            {
                text: 'Number of neighbors',
                value: KNNHyperparam.K
            }
        ]
    }

    get MODEL_TYPE_INFO() {
        return [
            {
                text: 'Text',
                value: 'text'
            },
            {
                text: 'Image',
                value: 'image'
            },
            {
                text: 'Numerical',
                value: 'numerical'
            },
            {
                text: 'Audio',
                value: 'audio'
            },
        ];
    }

}

module.exports = Scratch3LearningMLBlocks;
