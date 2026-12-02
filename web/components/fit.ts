/** How a 0-10 fit score is named and coloured, everywhere it is shown. */
export const fitWord = (score: number) => (score >= 7 ? "Strong fit" : score >= 4 ? "Possible fit" : "Weak fit");
export const fitTone = (score: number) => (score >= 7 ? "text-primary" : score >= 4 ? "text-foreground" : "text-danger");
