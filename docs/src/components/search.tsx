import DefaultSearchDialog from 'fumadocs-ui/components/dialog/search-default';
import type { SharedProps } from 'fumadocs-ui/contexts/search';

/** Search in the browser, with the index that the build wrote to search.json. */
export default function SearchDialog(props: SharedProps) {
  return (
    <DefaultSearchDialog {...props} type="static" api={`${import.meta.env.BASE_URL}search.json`} />
  );
}
