// The pages of the MkDocs site and where they go. The order is the one of the sidebar.
// This is the one list to change when a page gets another address or section.

export interface Page {
  /** The file below docs/docs. */
  old: string;
  /** The address below the base of the new site. */
  slug: string;
  /** The title in the old sidebar. */
  nav: string;
}

export interface Section {
  title: string;
  folder: string;
  pages: (Page | Section)[];
}

const page = (old: string, slug: string, nav: string): Page => ({
  old,
  slug,
  nav,
});

export const OLD_SITE = 'https://platodocs.netlify.app';
export const NEW_SITE = 'https://iqua.ece.toronto.edu/plato/docs';

const algorithm = (old: string, slug: string, nav: string) =>
  page(`examples/algorithms/${old}.md`, `examples/algorithms/${slug}`, nav);
const study = (old: string, slug: string, nav: string) =>
  page(`examples/case-studies/${old}.md`, `examples/case-studies/${slug}`, nav);
const same = (path: string, nav: string) => page(`${path}.md`, path, nav);

export const site: Section = {
  title: 'Plato',
  folder: '',
  pages: [
    page('index.md', '', 'Home'),
    same('install', 'Installation'),
    same('quickstart', 'Quick Start'),
    same('mlx', 'Native MLX'),
    {
      title: 'Examples',
      folder: 'examples',
      pages: [
        page('examples/Getting Started.md', 'examples/getting-started', 'Getting Started'),
        {
          title: 'Algorithms',
          folder: 'examples/algorithms',
          pages: [
            algorithm(
              '1. Server Aggregation Algorithms',
              'server-aggregation',
              'Server Aggregation Algorithms',
            ),
            algorithm(
              '2. Homomorphic Encryption',
              'homomorphic-encryption',
              'Homomorphic Encryption',
            ),
            algorithm(
              '3. Asynchronous Federated Learning Algorithms',
              'asynchronous',
              'Asynchronous Federated Learning',
            ),
            algorithm('4. Federated Unlearning', 'unlearning', 'Federated Unlearning'),
            algorithm(
              '5. Algorithms with Customized Client Training Loops',
              'client-training',
              'Customized Client Training Loops',
            ),
            algorithm(
              '6. Client Selection Algorithms',
              'client-selection',
              'Client Selection Algorithms',
            ),
            algorithm(
              '7. Split Learning Algorithms',
              'split-learning',
              'Split Learning Algorithms',
            ),
            algorithm(
              '8. Personalized Federated Learning Algorithms',
              'personalized',
              'Personalized Federated Learning',
            ),
            algorithm(
              '9. Personalized Federated Learning Algorithms based on Self-Supervised Learning',
              'self-supervised',
              'Self-Supervised Personalized FL',
            ),
            algorithm(
              '10. Algorithms based on Neural Architecture Search and Model Search',
              'model-search',
              'Model Search',
            ),
            algorithm(
              '11. Three-layer Federated Learning Algorithms',
              'three-layer',
              'Three-layer Federated Learning',
            ),
            algorithm(
              '12. Poisoning Detection Algorithms',
              'poisoning-detection',
              'Poisoning Detection',
            ),
            algorithm('13. Model Pruning Algorithms', 'model-pruning', 'Model Pruning'),
            algorithm(
              '14. Gradient Leakage Attacks and Defences',
              'gradient-leakage',
              'Gradient Leakage Attacks and Defences',
            ),
          ],
        },
        {
          title: 'Case Studies',
          folder: 'examples/case-studies',
          pages: [
            study('6. Qwen3 Federated LoRA', 'qwen3-lora', 'Qwen3 Federated LoRA'),
            study('1. LoRA', 'lora', 'Federated LoRA Fine-Tuning'),
            study('2. Composable Trainer', 'composable-trainer', 'Composable Trainer API'),
            study(
              '4. Server-side Lighteval for SmolLM2',
              'smollm2-lighteval',
              'Server-side Lighteval for SmolLM2',
            ),
          ],
        },
        same('examples/archived', 'Archived Research'),
      ],
    },
    {
      title: 'Configuration Settings',
      folder: 'configurations',
      pages: [
        same('configurations/overview', 'Overview'),
        same('configurations/general', 'General'),
        same('configurations/clients', 'Clients'),
        same('configurations/server', 'Server'),
        same('configurations/evaluation', 'Evaluation'),
        same('configurations/data', 'Data'),
        same('configurations/trainer', 'Trainer'),
        same('configurations/algorithm', 'Algorithm'),
        same('configurations/results', 'Results'),
        same('configurations/parameters', 'Parameters'),
      ],
    },
    {
      title: 'API Reference',
      folder: 'references',
      pages: [
        same('references/clients', 'Clients'),
        same('references/servers', 'Servers'),
        same('references/trainers', 'Trainers'),
        same('references/evaluators', 'Evaluators'),
      ],
    },
    same('development', "Developer's Guide"),
    same('deployment', 'Deployment Guide'),
    same('ccdb', 'Digital Research Alliance of Canada'),
    same('release-notes', 'Changes since 1.4.3'),
    same('misc', 'Miscellaneous Notes'),
  ],
};

export function allPages(section: Section = site): Page[] {
  return section.pages.flatMap((item) => ('pages' in item ? allPages(item) : [item]));
}
