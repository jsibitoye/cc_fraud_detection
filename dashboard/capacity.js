// A fixed ranking per window lets us compare successive prefixes.
// The variable daily fraction has no guaranteed order relative to fixed quotas.
const tiers = {
  ulb: ['10', '50', '100'],
  handbook: ['25', '50', '100', '200'],
};

export function compareTiers(cohort, dataset, policy) {
  if (!Object.hasOwn(tiers, cohort) || policy === 'random') {
    throw new Error('Choose a recorded policy and a supported cohort');
  }
  if (!Number.isSafeInteger(dataset.transactions) || !Number.isSafeInteger(dataset.fraud) ||
      dataset.fraud <= 0 || dataset.fraud > dataset.transactions ||
      !Number.isSafeInteger(dataset.periods) || dataset.periods <= 0) {
    throw new Error('Invalid cohort totals');
  }
  const rows = [];
  let previous;
  for (const key of tiers[cohort]) {
    const budget = dataset.budgets[key];
    const found = budget?.matches?.[policy];
    const reviews = budget?.reviews;
    if (!Number.isSafeInteger(reviews) || reviews <= 0 || reviews > dataset.transactions ||
        !Number.isSafeInteger(found) || found < 0 || found > Math.min(reviews, dataset.fraud) ||
        reviews - found > dataset.transactions - dataset.fraud) {
      throw new Error('Invalid or missing observed counts at tier ' + key);
    }
    if (previous) {
      const extra = reviews - previous.reviews;
      const gain = found - previous.found;
      if (extra <= 0 || gain < 0 || gain > extra) {
        throw new Error('Counts are incompatible with nested review queues');
      }
      rows.push({
        start: previous.key, end: key, extra, gain,
        other: extra - gain, yield: gain / extra,
      });
    }
    previous = { key, reviews, found };
  }
  return rows;
}


// Calculate from the validated number's decimal representation. A binary
// product such as 375 * 9.2 / 100 can otherwise fall just short of 34.5.
export function roundPercent(count, percent) {
  if (!Number.isSafeInteger(count) || count < 0 ||
      !Number.isFinite(percent) || percent < 0 || percent > 100) {
    throw new RangeError('Expected a whole count and a percentage from 0 through 100');
  }
  const [coefficient, exponent = '0'] = String(percent).split('e');
  const [whole, fraction = ''] = coefficient.split('.');
  const scale = 10n ** BigInt(2 + fraction.length - Number(exponent));
  const numerator = BigInt(count) * BigInt(whole + fraction);
  return Number((numerator + scale / 2n) / scale);
}
