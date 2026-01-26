const flattenTextDataset = (dataset) =>
  Array.from(dataset.values()).map(set => Array.from(set)).flat();

const mergeVocabulary = (currentVocabulary, incomingVocabulary) => {
  const base = Array.isArray(currentVocabulary) ? currentVocabulary : [];
  const incoming = Array.isArray(incomingVocabulary) ? incomingVocabulary : [];
  const combined = base.concat(incoming.filter(item => !base.includes(item)));
  return {
    vocabulary: combined,
    delta: combined.length - base.length
  };
};

module.exports = {
  flattenTextDataset,
  mergeVocabulary
};
