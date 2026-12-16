import torch

def predict_next_state(state, action, weight,bias):
    x=torch.cat([state,action])
    output=x@weight+bias
    next_state=state+output[:-1]
    return next_state
    
def rollout_errors(weight: torch.Tensor, bias: torch.Tensor, states: torch.Tensor, actions: torch.Tensor, horizon: int) -> torch.Tensor:
    """
    Returns the average distance between imagined and real states after 1, 2, ..., horizon imagined steps.
    """
    #trajectory length
    T=actions.shape[0]

    all_errors=[]

    #iterate through rollout length
    for j in range(1,horizon+1):
        errors=[]

        #valid starting points
        for t in range(T-j+1):
            imagined_state=states[t]

            for step in range(j):
                 imagined_state=predict_next_state(
                     imagined_state,
                     actions[t+step],
                     weight,
                     bias
                 )
            error=torch.linalg.vector_norm(imagined_state-states[t+j])
            errors.append(error)

        average_error=torch.stack(errors).mean()
        all_errors.append(average_error)

    return torch.stack(all_errors).to(torch.float32)