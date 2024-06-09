require("@babel/polyfill");
const ArgumentType = require('../../extension-support/argument-type');
const BlockType = require('../../extension-support/block-type');
const Runtime = require('../../engine/runtime');
const Cast = require('../../util/cast');
const base64js = require('base64-js');
const formatMessage = require('format-message');
const {
    deserializeToMap,
    numericalEncoder,
    useEncoder,
    getMobilenetEncoder,
    LMLSequential,
    KNN
} = require('lml-algorithms');
const getBlockIconURI = require("./blockIcon");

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
    NUMBER: 'number'
}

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
        console.log("RESET EXTERNO");
        this.reset();

        let that = this;
        this.runtime.on(Runtime.PROJECT_LOADED, () => {
            console.log("PROJECT LOADED");
            console.log("RESET INTERNO");
            this.reset();

            let params = new URLSearchParams(document.location.search);
            let loadModelFromEditor = parseInt(params.get("loadModel"));
            /**
             * Hay dos razones por las que se debe cargar el modelo:
             * 1) Se ha creado un modelo en lml-editor (modo básico o avanzado) y se ha hecho clic
             *    en el botón de Scratch (loadModelFromEditor = true)
             * 2) Se carga un sb3 que viene con un modelo (modo básico, avanzado o autónomo)
             *    (that.runtime.lmlModel.loadModel = true) 
             */
            if (that.runtime.lmlModel.loadModel || loadModelFromEditor) {
                that.loadModel();
            }
        });

        this.bcScratch = new BroadcastChannel('lml-scratch');
        this.bcEditor = new BroadcastChannel('lml-editor');
        this.bcEditor.addEventListener('message', message => {
            if (message.data == 'updateModel') {
                this.loadModel();
            }
        })

    }

    setAdvancedMode() {
        let params = new URLSearchParams(document.location.search);
        this.advanced = parseInt(params.get("advanced"));
        console.log(`advanced ${this.advanced}`);
    }

    setAutonomousMode() {
        let params = new URLSearchParams(document.location.search);
        this.autonomous = parseInt(params.get("autonomous"));
        console.log(`autonomous ${this.autonomous}`);
    }

    setURLModels() {
        let params = new URLSearchParams(document.location.search);
        this.urlModels = params.get("url_models");
        this.urlModels = (this.urlModels == null) ? 'http://localhost:5173' : this.urlModels;
        console.log(`url_models ${this.urlModels}`);
    }

    loadModel() {
        console.log("LOAD MODEl");
        if(!localStorage.getItem('lmlModelMetadata')){
            return;
        }
        this.runtime.lmlModel = JSON.parse(localStorage.getItem('lmlModelMetadata'));
        delete this.runtime.lmlModel['loadModel'];
        this.setEncoder(this.runtime.lmlModel.status.modelEditor);
        this.setModelAlgorithm(this.runtime.lmlModel.model.modelAlgorithm);

        /**
         * `this.runtime.lmlModel.dataset` era una cadena serializada que viene del localStorage
         * y aquí la asociamos al Mapa que se ha creado a partir de dicha cadena para que vaya
         * actualizándose a la par que el dataset. Cuando se vaya a guardar en sb3, se procederá, 
         * de nuevo, a la serialización del campo dataset del runtime.lmlModel.
         */
        this.runtime.lmlModel.dataset = deserializeToMap(this.runtime.lmlModel.dataset);
        
        switch (this.runtime.lmlModel.model.modelAlgorithm) {
            case 'sequential':
                if ('tensorflowjs_models/lml/weight_data' in localStorage) {
                    this.model.load('localstorage://lml').then(r => {
                        console.log(r);
                        console.log(this.model.model);
                    });
                }

                break;
            case 'knn':
                // TODO
                break;
            default:
                break;
        }

    }

    reset() {
        this.runtime.lmlModel = {
            model:{},
            status: {},
            loadModel: (this.runtime.lmlModel && this.runtime.lmlModel.loadModel)? this.runtime.lmlModel.loadModel : false
        };

        this.setAdvancedMode();
        this.setAutonomousMode();
        this.setURLModels();

        this.resetDataset();
        this.resetFeatures();

        this.setModelDataType('text');
        this.setModelAlgorithm('sequential');
        this.runtime.lmlModel.model.hyperparameters = {
            learningRate: 0.001,
            batchSize: 10,
            epochs: 20
        }

    }

    resetDataset() {
        this.runtime.lmlModel.dataset = new Map();
    }

    resetFeatures() {
        if (this.featureset) {
            this.featureset.forEach((element, key) => {
                this.featureset.get(key).dispose();
            });
        }

        this.featureset = new Map();
    }

    setModelDataType(modelDataType) {
        this.resetDataset();
        this.resetFeatures();
        this.setEncoder(modelDataType);
        this.runtime.lmlModel.status.modelEditor = modelDataType;
    }

    setModelAlgorithm(modelAlgorithm) {
        if (!('model' in this.runtime.lmlModel)) {
            this.runtime.lmlModel.model = {};
        }
        this.runtime.lmlModel.model.modelAlgorithm = modelAlgorithm;
        switch (modelAlgorithm) {
            case 'sequential':
                this.model = new LMLSequential;
                break;
            case 'knn':
                this.model = new KNN;
                break
        }
    }

    setEncoder(modelDataType) {
        switch (modelDataType) {
            case 'text':
                this.encoder = useEncoder;
                break;
            case 'image':
                this.encoder = getMobilenetEncoder(this.urlModels);
                break;
            case 'numerical':
                this.encoder = numericalEncoder;
                break;
        }
    }

    setModelHyperParameters() {
        this.model.setHyperParameters(this.runtime.lmlModel.model.hyperparameters);
    }

    saveModel() {
        switch (this.runtime.lmlModel.model.modelAlgorithm) {
            case 'sequential':
                this.model.model.save('localstorage://lml').then(r => {
                    this.bcScratch.postMessage('updateModel');
                });
                break;
            case 'knn':
                // TODO
                break;
            default:
                break;
        }
    }

    encodeDataURI(asset) {
        let data = base64js.fromByteArray(asset.data)
        return `data:${asset.assetType.contentType};base64,${data}`;
    }

    getBlocks() {
        let blocks = [];
        blocks = blocks.concat(
            [
                {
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
                },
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
                }
            ]
        );
        if (this.advanced || this.autonomous) {
            blocks = blocks.concat(
                [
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
                        opcode: 'learnAndWait',
                        text: formatMessage({
                            id: 'learningml.learnAndWait',
                            default: 'Learn and wait',
                            description: 'Build a new model'
                        }),
                    },
                ]
            )
        }

        blocks = blocks.concat(
            [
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
                }
            ]
        );

        if (this.autonomous) {
            blocks = blocks.concat(
                [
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
                    /// COMMON BLOCKS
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
                ]
            )
        }

        console.log(blocks);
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
            color3: "#61CE70",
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
    classify(item) {
        if (!this.encoder) {
            return 'NO ENCODER YET';
        }

        return this.encoder([item]).then(features => {
            return this.model.classify(features);
        }).then(results => {
            console.log(results);
            return results[0][0]
        })
    }

    confidence(item) {
        if (!this.encoder) {
            return 'NO ENCODER YET';
        }

        return this.encoder([item]).then(features => {
            return this.model.classify(features);
        }).then(results => {
            console.log(results);
            let r = parseFloat(100 * results[0][1]).toFixed(3).toString();
            if (r.includes('.')) {
                r = r.replace(/\.?0+$/, '');
            }
            return r;
        })

    }

    classifyItem(args, utils) {
        if (this.runtime.lmlModel.status.modelEditor == 'image') {
            if (args.ITEM == '%__video__%') {
                return this._classifyVideoImage();
            } else {
                return this._classifyCostumeImage(args, utils);
            }
        } else {
            return this.classify(args.ITEM);
        }

    }

    confidenceItem(args, utils) {
        if (this.runtime.lmlModel.status.modelEditor == 'image') {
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
            return Promise.resolve("NO_IMAGE");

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

        return Promise.resolve("NO VIDEO");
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

    addItemToLabel(args, utils) {
        let item;
        let label = args.LABEL;

        switch (this.runtime.lmlModel.status.modelEditor) {
            case 'text':
                if (typeof args.ITEM != 'string' || args.ITEM == '%__video__%') {
                    return Promise.resolve('BAD STRING');
                }
                item = args.ITEM;
                break;
            case 'image':
                if (args.ITEM == '%__video__%') {
                    let video = this.runtime.ioDevices.video.provider._video;
                    if (!video) return Promise.resolve("video is off");

                    video.height = IMAGE_SIZE;
                    video.width = IMAGE_SIZE;

                    item = this.takeSnapshot(video);

                } else if (Number.isInteger(args.ITEM)) {
                    let sprite = utils.target.sprite.costumes[args.ITEM - 1];
                    item = this.encodeDataURI(sprite.asset);
                } else {
                    return Promise.resolve('BAD IMAGE');
                }
                break;
            case 'numerical':
                if (!this.isValidNumberEntry(args.ITEM)) {
                    return Promise.resolve('BAD NUMBER OR BAD DIMENSION');
                }
                item = args.ITEM;
                break;
        }

        if (!('labels' in this.runtime.lmlModel.model)) {
            this.runtime.lmlModel.model.labels = [];
        }

        if (!this.runtime.lmlModel.dataset.has(label)) {
            this.runtime.lmlModel.model.labels.push(label);
            this.runtime.lmlModel.dataset.set(label, new Set());
            this.bcScratch.postMessage({
                operation: 'addLabel',
                label: label
            })
            setTimeout(() => {
                this.bcScratch.postMessage({
                    operation: 'addItemToLabel',
                    label: label,
                    item: item
                })
            }, 0);
        } else {
            this.bcScratch.postMessage({
                operation: 'addItemToLabel',
                label: label,
                item: item
            })
        }

        this.runtime.lmlModel.dataset.set(label, this.runtime.lmlModel.dataset.get(label).add(item));

        console.log(this.runtime.lmlModel.dataset);

        return Promise.resolve("OK");

    }

    removeLabel(args) {
        this.runtime.lmlModel.dataset.delete(args.LABEL);
        this.featureset.delete(args.LABEL);
        const index = this.runtime.lmlModel.model.labels.indexOf(args.LABEL);
        if (index > -1) {
            this.runtime.lmlModel.model.labels.splice(index, 1);
        }

        this.bcScratch.postMessage({
            operation: 'removeLabel',
            label: args.LABEL
        })

        console.log(this.runtime.lmlModel.dataset);
        console.log(this.featureset);
    }


    fromCSV2Array(csv) {
        return csv.split(",").map(v => parseFloat(v));
    }

    isValidNumberEntry(entry) {
        let items = this.fromCSV2Array(entry);

        // primero miramos que todas los items separados por coma sean números
        if (items.some(item => isNaN(item))) return false;

        // después comprobamos si this.dimension es nulo, lo cual significa que es
        // la primera entrada y será la que define la dimensión de los vectores
        if (this.dimension == undefined) {
            this.dimension = items.length;
        }

        // por último comprobamos que la dimensión del array items coincida con this.dimension
        if (this.dimension != items.length) return false;

        // si hemos llegado hasta aquí, todo está bien
        return true;

    }

    opsetModelDataType(args) {
        this.setModelDataType(args.MODEL_TYPE);
    }

    opsetModelAlgorithm(args) {
        this.setModelAlgorithm(args.MODEL_ALGORITHM);
    }

    setSequentialHyperParam(args) {
        console.log(args);
        switch (args.SEQUENTIAL_HYPERPARAM) {
            case 'epochs':
                this.runtime.lmlModel.model.hyperparameters.sequential.epochs = parseInt(args.VALUE);
                break;
            case 'batchSize':
                this.runtime.lmlModel.model.hyperparameters.sequential.batchSize = parseInt(args.VALUE);
                break;
            case 'learningRate':
                this.runtime.lmlModel.model.hyperparameters.sequential.learningRate = parseFloat(args.VALUE);
                break;

        }

    }

    setKNNHyperParam(args) {
        console.log(args);
        this.runtime.lmlModel.model.hyperparameters.knn.K = parseInt(args.VALUE);
    }

    setDimension(args) {
        this.dimension = args.DIMENSION;
    }

    learnAndWait(args) {
        if (this.runtime.lmlModel.dataset.size < 2) {
            return Promise.resolve('TWO OR MORE CLASSES ARE NEEDED FOR LEARNING');
        }
        this.setModelHyperParameters();
        this.resetFeatures();

        let promises = [];

        this.runtime.lmlModel.dataset.forEach((element, key) => {
            promises.push(this.encoder(Array.from(element)).then(features => {
                this.featureset.set(key, features);
            }));
        });

        return Promise.all(promises).then(() => {
            console.log(this.featureset);
            return this.model.train(this.featureset).then(result => {
                console.log(result);
                this.saveModel();
                return 'LEARNING COMPLETED';
            });
        });
    }

    debug() {
        console.log("DEBUG");
        console.log(this.runtime.lmlModel.dataset);
        console.log(this.featureset);
        console.log(this.model);
        console.log("this.runtime.lmlModel");
        console.log(this.runtime.lmlModel);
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
                text: 'Number',
                value: 'number'
            }
        ];
    }

}

module.exports = Scratch3LearningMLBlocks;