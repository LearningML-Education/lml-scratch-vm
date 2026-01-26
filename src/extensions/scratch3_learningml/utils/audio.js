const serializeSound = (obj) =>
  JSON.stringify({
    ...obj,
    rawAudio: {
      ...obj.rawAudio,
      data: Array.from(obj.rawAudio.data)
    },
    spectrogram: {
      ...obj.spectrogram,
      data: Array.from(obj.spectrogram.data)
    }
  });

const deserializeSound = (serializedObj) => {
  const obj = JSON.parse(serializedObj);
  return {
    ...obj,
    rawAudio: {
      ...obj.rawAudio,
      data: new Float32Array(obj.rawAudio.data)
    },
    spectrogram: {
      ...obj.spectrogram,
      data: new Float32Array(obj.spectrogram.data)
    }
  };
};

module.exports = {
  serializeSound,
  deserializeSound
};
