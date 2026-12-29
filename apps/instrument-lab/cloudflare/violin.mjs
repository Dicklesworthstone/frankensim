// Matched files are served directly by Assets: the page and its code. The takes,
// the share cards and the listening room are at STUDIOS.
export default {
  fetch(request,env){return env.STUDIOS.fetch(request);}
};
