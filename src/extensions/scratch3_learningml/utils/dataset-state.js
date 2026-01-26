class DatasetState {
  constructor() {
    this.dataset = new Map();
    this.features = new Map();
  }

  resetDataset(labels) {
    this.dataset = new Map();
    if (labels) {
      labels.length = 0;
    }
  }

  resetFeatures() {
    if (this.features) {
      this.features.forEach((tensor) => {
        if (tensor && typeof tensor.dispose === 'function') {
          tensor.dispose();
        }
      });
    }
    this.features = new Map();
  }

  ensureLabel(label, labels) {
    if (this.dataset.has(label)) {
      return;
    }
    if (labels && !labels.includes(label)) {
      labels.push(label);
    }
    this.dataset.set(label, new Set());
  }

  addItem(label, item, labels) {
    this.ensureLabel(label, labels);
    this.dataset.get(label).add(item);
  }

  removeLabel(label, labels) {
    this.dataset.delete(label);
    this.features.delete(label);
    if (!labels) {
      return;
    }
    const index = labels.indexOf(label);
    if (index > -1) {
      labels.splice(index, 1);
    }
  }

  setFeature(label, features) {
    this.features.set(label, features);
  }
}

module.exports = DatasetState;
