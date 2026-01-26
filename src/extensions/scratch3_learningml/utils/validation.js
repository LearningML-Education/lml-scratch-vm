const fromCSV2Array = (csv) => csv.split(',').map(v => parseFloat(v));

const parseNumericalEntry = (entry, currentDimension) => {
  const items = fromCSV2Array(entry);

  if (items.some(item => isNaN(item))) {
    return { valid: false, dimension: currentDimension };
  }

  let dimension = currentDimension;
  if (dimension === undefined) {
    dimension = items.length;
  }

  if (dimension !== items.length) {
    return { valid: false, dimension };
  }

  return { valid: true, dimension };
};

module.exports = {
  fromCSV2Array,
  parseNumericalEntry
};
