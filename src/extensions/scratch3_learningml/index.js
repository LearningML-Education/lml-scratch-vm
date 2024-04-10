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

const Algorithm = {
    SEQUENTIAL: 'sequential',
    KNN: 'knn'
}

const SequentialHyperparam = {
    EPOCHS: 'epochs',
    BATCH_SIZE: 'batch size',
    LEARNING_RATE: 'learning rate'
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
        let mobilenetEncoder = getMobilenetEncoder('http://localhost:5173');

        this.encoders = {
            text: useEncoder,
            image: mobilenetEncoder,
            numerical: numericalEncoder
        };

        this.model = {
            sequential: new LMLSequential(),
            knn: new KNN()
        }

        this.dataset = new Map();

        this.featureset = new Map();

        this.modelType = 'TEXT';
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
                        default: 'Classify number [NUMBERS]',
                        description: 'classify a set of numbers'
                    }),
                    arguments: {
                        NUMBERS: {
                            type: ArgumentType.STRING,
                            defaultValue: '1,2,3,4'
                        }
                    }
                },
                {
                    opcode: 'confidenceNumerical',
                    blockType: BlockType.REPORTER,
                    text: formatMessage({
                        id: 'learningml.confidencenumerical',
                        default: 'Confidence for numbers [NUMBERS]',
                        description: 'Confidence of a classification'
                    }),
                    arguments: {
                        NUMBERS: {
                            type: ArgumentType.STRING,
                            defaultValue: '1,2,3,4'
                        }
                    }
                },
                {
                    opcode: 'addNumbersToLabel',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'learningml.addnumberstolabel',
                        default: 'Add numbers [ENTRY] to label [LABEL]',
                        description: 'Add a set of numbers to a label or class'
                    }),
                    arguments: {
                        ENTRY: {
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
                    opcode: 'chooseMLAlgorithm',
                    text: formatMessage({
                        id: 'learningml.choosemlalgorithm',
                        default: 'Use [ALGORITHM] for learning',
                        description: 'Choose Machine Learning Algorithm to build a model'
                    }),
                    arguments: {
                        ALGORITHM: {
                            type: ArgumentType.STRING,
                            menu: 'ALGORITHM',
                            defaultValue: Algorithm.SEQUENTIAL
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
                ALGORITHM: {
                    acceptReporters: true,
                    items: this.ALGORITHM_INFO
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

    classifyText(args) {
        let modelType = localStorage.getItem("modelType");
        if (modelType != 'text') {
            return 'NO TEXT MODEL';
        }

        return lmlMessageProtocol.lmlRequest("classify_text", [Cast.toString(args.TEXT)]);
    }

    confidenceText(args) {
        let modelType = localStorage.getItem("modelType");
        if (modelType != 'text') {
            return 'NO TEXT MODEL';
        }

        return lmlMessageProtocol.lmlRequest("confidence_text", [Cast.toString(args.TEXT)]);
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

    _classifyCostumeImage(operation, args, utils) {
        let sprite = utils.target.sprite.costumes[args.ITEM - 1];

        if (sprite == undefined)
            return Promise.resolve("NO_IMAGE");

        let src = this.encodeDataURI(sprite.asset);

        return lmlMessageProtocol.lmlRequest(operation, [src]);

    }

    _classifyVideoImage(operation) {

        if (this.runtime.ioDevices.video.provider._video != null) {

            // Get image data from video element
            let video = this.runtime.ioDevices.video.provider._video;
            video.height = IMAGE_SIZE;
            video.width = IMAGE_SIZE;

            let src = this.takeSnapshot(video);

            return lmlMessageProtocol.lmlRequest(operation, [src]);

        }

        return Promise.resolve("NO VIDEO");
    }

    classifyImage(args, utils) {
        let modelType = localStorage.getItem("modelType");
        if (modelType != 'image') {
            return 'NO IMAGE MODEL';
        }
        if (args.ITEM == 'video') {
            return this._classifyVideoImage("classify_image");
        } else {
            return this._classifyCostumeImage("classify_image", args, utils);
        }
    }

    confidenceImage(args, utils) {
        let modelType = localStorage.getItem("modelType");
        if (modelType != 'image') {
            return 'NO IMAGE MODEL';
        }
        if (args.ITEM == 'video') {
            return this._classifyVideoImage("confidence_image");
        } else {
            return this._classifyCostumeImage("confidence_image", args, utils);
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
        let modelType = localStorage.getItem("modelType");
        if (modelType != 'numerical') {
            return 'NO NUMERICAL MODEL';
        }

        return lmlMessageProtocol.lmlRequest("classify_numerical", [Cast.toString(args.NUMBERS)]);
    }

    confidenceNumerical(args) {
        let modelType = localStorage.getItem("modelType");
        if (modelType != 'numerical') {
            return 'NO NUMERICAL MODEL';
        }

        return lmlMessageProtocol.lmlRequest("confidence_numerical", [Cast.toString(args.NUMBERS)]);
    }


    addTextToLabel(args) {
        console.log(args);

        let modelType = localStorage.getItem("modelType");
        if (modelType != 'text') {
            return 'NO TEXT MODEL';
        }
    }

    addImageToLabel(args) {
        console.log(args);
        let modelType = localStorage.getItem("modelType");
        if (modelType != 'image') {
            return 'NO IMAGE MODEL';
        }
        if (args.ITEM == 'video') {
            let video = this.runtime.ioDevices.video.provider._video;
            if (!video) return new Promise(resolve => { resolve("video is off") });

            video.height = IMAGE_SIZE;
            video.width = IMAGE_SIZE;

            let src = this.takeSnapshot(video);

            return lmlMessageProtocol.lmlRequest('add_image_to_label', [src, args.LABEL])
        } else {
            let sprite = utils.target.sprite.costumes[args.ITEM - 1];
            let src = this.encodeDataURI(sprite.asset);

            return lmlMessageProtocol.lmlRequest('add_image_to_label', [src, args.LABEL]);
        }
    }

    addNumberToLabel() {
        console.log(args);

    }

    setModelType(args) {
        console.log(args);
    }

    chooseMLAlgorithm(args) {
        console.log(args);
    }

    setSequentialHyperParam(args) {
        console.log(args);
    }

    setKNNHyperParam(args) {
        console.log(args);
    }

    get ALGORITHM_INFO() {
        return [{
            text: 'Sequential',
            value: Algorithm.SEQUENTIAL
        },
        {
            text: 'KNN',
            value: Algorithm.KNN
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