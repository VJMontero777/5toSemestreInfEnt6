function confirmNotify(id){
  if(confirm("¿Enviar alerta al ciudadano?")){
    window.location = "/notify/" + id;
  }
}
function changeStatus(id){
  const nuevo = prompt("Nuevo estado (Recibido | En revisión | Observado | Aprobado | Denegado):","En revisión");
  if(nuevo){
    fetch("/tramites/"+id+"/estado", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({estado:nuevo})
    }).then(()=>location.reload());
  }
}
