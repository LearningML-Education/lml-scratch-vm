require("@babel/polyfill");
const ArgumentType = require('../../extension-support/argument-type');
const BlockType = require('../../extension-support/block-type');
const Runtime = require('../../engine/runtime');
const Cast = require('../../util/cast');
const base64js = require('base64-js');
const formatMessage = require('format-message');
const { getMobilenetEncoder,
    numericalEncoder,
    useEncoder,
    LMLSequential,
    KNN } = require('lml-algorithms');
const getBlockIconURI = require("./blockIcon");

const lmlMessageProtocol = require('../lml_message_protocol');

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

const Model = {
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

        this.encoder = useEncoder;

        this.model = new LMLSequential();

        this.hyperparameters = {
            sequential: {
                learningRate: 0.001,
                batchSize: 10,
                epochs: 20
            },
            knn: {
                k: 5
            }
        }

        this.dataset = new Map();

        this.featureset = new Map();

        this.modelType = 'text';
    }

    encodeDataURI(asset) {
        let data = base64js.fromByteArray(asset.data)
        return `data:${asset.assetType.contentType};base64,${data}`;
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
            blocks: [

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
                            defaultValue: 'text'
                        }
                    }
                },

                // TEXT BLOCKS

                {
                    opcode: 'classifyText',
                    blockType: BlockType.REPORTER,
                    text: formatMessage({
                        id: 'learningml.classifytext',
                        default: 'Classify text [TEXT]',
                        description: 'classify a text'
                    }),
                    arguments: {
                        TEXT: {
                            type: ArgumentType.STRING,
                            defaultValue: 'text'
                        }
                    }
                },
                {
                    opcode: 'confidenceText',
                    blockType: BlockType.REPORTER,
                    text: formatMessage({
                        id: 'learningml.confidencetext',
                        default: 'Confidence for text [TEXT]',
                        description: 'Confidence of a classificatiom'
                    }),
                    arguments: {
                        TEXT: {
                            type: ArgumentType.STRING,
                            defaultValue: 'text'
                        }
                    }
                },
                {
                    opcode: 'addTextToLabel',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'learningml.addtexttolabel',
                        default: 'Add text [ENTRY] to label [LABEL]',
                        description: 'Add a text to a label or class'
                    }),
                    arguments: {
                        ENTRY: {
                            type: ArgumentType.STRING,
                            defaultValue: 'text'
                        },
                        LABEL: {
                            type: ArgumentType.STRING,
                            defaultValue: 'label'
                        }
                    }
                },

                /// IMAGE BLOCKS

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
                    opcode: 'classifyImage',
                    blockType: BlockType.REPORTER,
                    text: formatMessage({
                        id: 'learningml.classifyimage',
                        default: 'Classify image [ITEM]',
                        description: 'Classiffy image'
                    }),

                    arguments: {
                        ITEM: {
                            type: ArgumentType.STRING,
                            defaultValue: 'disfraz'
                        }
                    }
                },
                {
                    opcode: 'confidenceImage',
                    blockType: BlockType.REPORTER,
                    text: formatMessage({
                        id: 'learningml.confidenceimage',
                        default: 'Confidence for image [ITEM]',
                        description: 'Confidence for image'
                    }),

                    arguments: {
                        ITEM: {
                            type: ArgumentType.STRING,
                            defaultValue: 'disfraz'
                        }
                    }
                },

                {
                    opcode: 'addImageToLabel',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'learningml.addimagetolabel',
                        default: 'Add image [ITEM] to label [LABEL]',
                        description: 'Add an image to a label or class'
                    }),
                    arguments: {
                        ITEM: {
                            type: ArgumentType.STRING,
                            defaultValue: 'image'
                        },
                        LABEL: {
                            type: ArgumentType.STRING,
                            defaultValue: 'dsf'
                        }
                    }
                },

                // NUMBER BLOCKS

                {
                    opcode: 'classifyNumbers',
                    blockType: BlockType.REPORTER,
                    text: formatMessage({
                        id: 'learningml.classifynumbers',
                        default: 'Classify number [NUMBER]',
                        description: 'classify a set of numbers'
                    }),
                    arguments: {
                        NUMBER: {
                            type: ArgumentType.STRING,
                            defaultValue: '1,2,3,4'
                        }
                    }
                },
                {
                    opcode: 'confidenceNumbers',
                    blockType: BlockType.REPORTER,
                    text: formatMessage({
                        id: 'learningml.confidencenumbers',
                        default: 'Confidence for numbers [NUMBER]',
                        description: 'Confidence of a classification'
                    }),
                    arguments: {
                        NUMBER: {
                            type: ArgumentType.STRING,
                            defaultValue: '1,2,3,4'
                        }
                    }
                },
                {
                    opcode: 'addNumberToLabel',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'learningml.addNumberToLabel',
                        default: 'Add numbers [NUMBER] to label [LABEL]',
                        description: 'Add a set of numbers to a label or class'
                    }),
                    arguments: {
                        NUMBER: {
                            type: ArgumentType.STRING,
                            defaultValue: '1,2,3,4'
                        },
                        LABEL: {
                            type: ArgumentType.STRING,
                            defaultValue: 'label'
                        }
                    }
                },

                /// COMMON BLOCKS

                {
                    opcode: 'setModelType',
                    text: formatMessage({
                        id: 'learningml.setModelType',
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
                    opcode: 'chooseModel',
                    text: formatMessage({
                        id: 'learningml.chooseModel',
                        default: 'Use [MODEL] for learning',
                        description: 'Choose Machine Learning ModelType to build a model'
                    }),
                    arguments: {
                        MODEL: {
                            type: ArgumentType.STRING,
                            menu: 'MODEL',
                            defaultValue: Model.SEQUENTIAL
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
                // 
                // {
                //     opcode: 'learnFromTextAndWait',
                //     blockType: BlockType.COMMAND,
                //     text: formatMessage({
                //         id: 'learningml.learnandwait',
                //         default: 'Learn from texts dataset and wait',
                //         description: 'Learn from texts dataset and wait'
                //     })
                // }
            ],
            menus: {

                VIDEO_STATE: {
                    acceptReporters: true,
                    items: this.VIDEO_STATE_INFO
                },
                MODEL: {
                    acceptReporters: true,
                    items: this.MODEL_INFO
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
        return this.encoder([item]).then(features => {
            return this.model.classify(features);
        }).then(results => {
            console.log(results);
            return results[0][0]
        })
    }

    confidence(item) {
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
        if (this.modelType == 'image') {
            if (args.ITEM == 'video') {
                return this._classifyVideoImage();
            } else {
                return this._classifyCostumeImage(args, utils);
            }
        } else {
            return this.classify(args.ITEM);
        }

    }

    confidenceItem(args, utils) {
        if (this.modelType == 'image') {
            if (args.ITEM == 'video') {
                return this._classifyVideoImage(false);
            } else {
                return this._classifyCostumeImage(args, utils, false);
            }
        } else {
            return this.confidence(args.ITEM);
        }
    }

    classifyText(args) {
        if (this.modelType != 'text') {
            return 'NO TEXT MODEL';
        }

        return this.classify(args.TEXT);
    }

    confidenceText(args) {
        if (this.modelType != 'text') {
            return 'NO TEXT MODEL';
        }

        return this.confidence(args.TEXT);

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

    classifyImage(args, utils) {
        if (this.modelType != 'image') {
            return 'NO IMAGE MODEL';
        }
        if (args.ITEM == 'video') {
            return this._classifyVideoImage();
        } else {
            return this._classifyCostumeImage(args, utils);
        }
    }

    confidenceImage(args, utils) {
        if (this.modelType != 'image') {
            return 'NO IMAGE MODEL';
        }
        if (args.ITEM == 'video') {
            return this._classifyVideoImage(false);
        } else {
            return this._classifyCostumeImage(args, utils, false);
        }
    }

    currentCostume(args, utils) {
        return utils.target.currentCostume + 1;
    }

    videoImage(args, utils) {
        return InputType.VIDEO;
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

    classifyNumbers(args) {
        if (this.modelType != 'number') {
            return 'NO NUMERICAL MODEL';
        }

        return this.classify(args.NUMBER)

    }

    confidenceNumbers(args) {
        if (this.modelType != 'number') {
            return 'NO NUMERICAL MODEL';
        }

        return this.confidence(args.NUMBER)
    }

    addItemToLabel(item, label) {
        if (!this.dataset.has(label)) {
            this.dataset.set(label, new Set());
        }

        this.dataset.set(label, this.dataset.get(label).add(item));

        console.log(this.dataset);

    }

    addTextToLabel(args) {
        console.log(args);

        if (this.modelType != 'text') {
            return 'NO TEXT MODEL';
        }

        this.addItemToLabel(args.ENTRY, args.LABEL);

        console.log(this.dataset);

    }

    addImageToLabel(args, utils) {
        console.log(args);

        if (this.modelType != 'image') {
            return 'NO IMAGE MODEL';
        }

        let src;
        if (args.ITEM == 'video') {
            let video = this.runtime.ioDevices.video.provider._video;
            if (!video) return new Promise(resolve => { resolve("video is off") });

            video.height = IMAGE_SIZE;
            video.width = IMAGE_SIZE;

            src = this.takeSnapshot(video);

            console.log(src);
        } else {
            let sprite = utils.target.sprite.costumes[args.ITEM - 1];
            src = this.encodeDataURI(sprite.asset);

            console.log(src);
        }
        this.addItemToLabel(src, args.LABEL);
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

    addNumberToLabel(args) {
        if (this.modelType != 'number') {
            return 'NO NUMBER MODEL';
        }

        if (!this.isValidNumberEntry(args.NUMBER)) {
            return 'BAD NUMBER';
        }

        this.addItemToLabel(args.NUMBER, args.LABEL);

    }

    setModelType(args) {
        this.modelType = args.MODEL_TYPE
        switch (args.MODEL_TYPE) {
            case 'text':
                this.encoder = useEncoder;
                break;
            case 'image':
                this.encoder = getMobilenetEncoder('http://localhost:5173');
                break;
            case 'number':
                this.encoder = numericalEncoder;
        }
    }

    chooseModel(args) {
        console.log(args);
        switch (args.MODEL) {
            case 'sequential':
                this.model = new LMLSequential;
                break;
            case 'knn':
                this.model = new KNN;
                break;
            default:
                this.model = new LMLSequential;
        }
    }

    setSequentialHyperParam(args) {
        console.log(args);
        switch (args.SEQUENTIAL_HYPERPARAM) {
            case 'epochs':
                this.hyperparameters.sequential.epochs = parseInt(args.VALUE);
                break;
            case 'batchSize':
                this.hyperparameters.sequential.batchSize = parseInt(args.VALUE);
                break;
            case 'learningRate':
                this.hyperparameters.sequential.learningRate = parseFloat(args.VALUE);
                break;

        }
    }

    setKNNHyperParam(args) {
        console.log(args);
        set.hyperparameters.knn.K = parseInt(args.VALUE);
    }

    learnAndWait(args) {
        switch (this.modelType) {
            case 'sequential':
                this.model = new LMLSequential;
                this.model.setHyperParameters(this.hyperparameters['sequential']);
                break;
            case 'knn':
                this.model = new KNN;
                this.model.setHyperParameters(this.hyperparameters['knn']);
                break;
        }

        console.log(this.model);

        let promises = [];
        this.featureset = new Map();
        this.dataset.forEach((element, key) => {
            promises.push(this.encoder(Array.from(element)).then(features => {
                this.featureset.set(key, features);
            }));
        });

        console.log(this.featureset);

        return Promise.all(promises).then(() => {
            this.model.train(this.featureset).then(result => {
                console.log(result);
            });
        });
    }

    get MODEL_INFO() {
        return [{
            text: 'sequential',
            value: ModelType.SEQUENTIAL
        },
        {
            text: 'knn',
            value: ModelType.KNN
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

    // learnFromTextAndWait(args) {
    //     let modelType = localStorage.getItem("modelType");
    //     if (modelType != 'text') {
    //         return 'NO TEXT MODEL';
    //     }

    //     return lmlMessageProtocol.lmlRequest("learn_and_wait", []);
    // }

}

module.exports = Scratch3LearningMLBlocks;